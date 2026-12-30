use darkroom_index::color_engine::{ColorEngine, config::*, plan::RenderPlan, spaces};
use darkroom_index::image_processing::GpuContext;
use image::{ImageBuffer, Rgba};
use std::sync::{Arc, Mutex};

fn config() -> PipelineConfig {
    PipelineConfig {
        controls: Default::default(),
        process_version: 3,
        source: SourceColor {
            primaries: Primaries::Srgb,
            transfer: Transfer::Srgb,
            reference: ReferenceDomain::Display,
        },
        working_space: Primaries::DavinciWideGamut,
        output_lut: None,
        output_rendering: OutputRendering::DisplayPassthroughV1,
    }
}

#[test]
fn configuration_is_explicit_and_versioned() {
    for v in 0..=2 {
        assert_eq!(engine_for_version(v).unwrap(), EngineVersion::V3);
    }
    assert_eq!(engine_for_version(3).unwrap(), EngineVersion::V3);
    assert!(engine_for_version(4).is_err());
    let c = config();
    let mut json = serde_json::to_value(&c).unwrap();
    assert_eq!(
        serde_json::from_value::<PipelineConfig>(json.clone()).unwrap(),
        c
    );
    json["highlights"] = 30.into();
    assert!(serde_json::from_value::<PipelineConfig>(json).is_err());
    for invalid in [f32::NAN, f32::INFINITY, 21.0] {
        let mut c = config();
        c.controls.tone.exposure = invalid;
        assert!(RenderPlan::build(c).is_err());
    }
    let mut c = config();
    c.output_rendering = OutputRendering::SceneShoulderV1;
    assert!(RenderPlan::build(c).is_err());
    let p = RenderPlan::build(config()).unwrap();
    assert_eq!(
        p.fingerprint("content-A"),
        RenderPlan::build(config())
            .unwrap()
            .fingerprint("content-A")
    );
    assert_ne!(p.fingerprint("content-A"), p.fingerprint("content-B"));
    let mut c = config();
    c.controls.tone.exposure = 1.0;
    assert_ne!(
        p.fingerprint("content-A"),
        RenderPlan::build(c).unwrap().fingerprint("content-A")
    );
}

#[test]
fn published_space_and_transfer_contracts() {
    let xyz = spaces::rgb_to_xyz(Primaries::DavinciWideGamut) * glam::DVec3::X;
    assert!((xyz - glam::DVec3::new(0.70062239, 0.27411851, -0.09896291)).length() < 1e-12);
    let forward = spaces::conversion(Primaries::Srgb, Primaries::DavinciWideGamut);
    let inverse = spaces::conversion(Primaries::DavinciWideGamut, Primaries::Srgb);
    assert!((forward * glam::DVec3::ONE - glam::DVec3::ONE).length() < 1e-7);
    let signed_hdr = glam::DVec3::new(-0.2, 0.18, 12.0);
    assert!((inverse * forward * signed_hdr - signed_hdr).length() < 1e-12);
    for (linear, encoded) in [
        (-0.01, -0.104443),
        (0.0, 0.0),
        (0.18, 0.336043),
        (1.0, 0.513837),
        (10.0, 0.756599),
        (100.0, 1.0),
    ] {
        assert!((spaces::encode_intermediate(linear) - encoded).abs() < 1e-6);
        assert!(
            (spaces::decode(
                spaces::encode_intermediate(linear),
                Transfer::DavinciIntermediate
            ) - linear)
                .abs()
                < 1e-9
        );
    }
}

/// Oklab is defined on XYZ, so composing it with the working primaries and
/// routing through sRGB first are the same transform. Pinning that is what
/// lets the shader drop the detour without changing a pixel.
#[test]
fn spaces_compose_to_the_same_oklab() {
    let direct = spaces::lms_from_rgb(Primaries::DavinciWideGamut);
    let detour = spaces::lms_from_rgb(Primaries::Srgb)
        * spaces::conversion(Primaries::DavinciWideGamut, Primaries::Srgb);
    for c in 0..3 {
        assert!(
            (direct.col(c) - detour.col(c)).length() < 1e-12,
            "composed Oklab differs from the sRGB route: {direct} vs {detour}"
        );
    }
    // Oklab's own published constants are not self-consistent: the XYZ route
    // and the sRGB route differ in the fourth decimal. Record the size of that
    // gap so a future change to either constant is a deliberate one.
    let via_xyz = spaces::lms_from_rgb_via_xyz(Primaries::Srgb);
    let gap = (via_xyz - spaces::lms_from_rgb(Primaries::Srgb))
        .to_cols_array()
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(
        (1e-5..1e-3).contains(&gap),
        "published Oklab constants now disagree by {gap}"
    );
    assert!(
        (spaces::rgb_from_lms(Primaries::DavinciWideGamut) * direct - glam::DMat3::IDENTITY)
            .to_cols_array()
            .iter()
            .all(|v| v.abs() < 1e-9)
    );
}

#[test]
fn creative_controls_are_strict_and_part_of_saved_identity() {
    use darkroom_index::color_engine::{application::controls, controls::Controls};
    use serde_json::json;
    assert_eq!(controls(&json!({"v3":{}})).unwrap(), Controls::default());
    for invalid in [
        json!({"revision":2}),
        json!({"saturation":101}),
        json!({"bands":[[0,0,0]]}),
    ] {
        assert!(controls(&json!({"v3":invalid})).is_err());
    }
    let mut edited = config();
    edited.controls.tone.exposure = 0.75;
    edited.controls.tone.contrast = 0.2;
    edited.controls.bands[0] = [30., -20., 10.];
    edited.controls.grading[2] = [240., 25., 0.];
    let serialized = serde_json::to_string(&edited).unwrap();
    let reopened: PipelineConfig = serde_json::from_str(&serialized).unwrap();
    assert_eq!(edited, reopened);
    assert_eq!(
        RenderPlan::build(edited).unwrap().fingerprint("source"),
        RenderPlan::build(reopened).unwrap().fingerprint("source")
    );
    let mut c = config();
    c.controls.hue = f32::NAN;
    assert!(RenderPlan::build(c).is_err());
}

#[test]
fn render_fingerprint_includes_bound_data_and_scale() {
    use darkroom_index::color_engine::cube::CubeLut;
    let mut plan = RenderPlan::build(config()).unwrap();
    let bare = plan.fingerprint("source");
    plan.set_render_scale(0.5);
    let scaled = plan.fingerprint("source");
    assert_ne!(bare, scaled);
    let cube = CubeLut::parse(&format!("LUT_3D_SIZE 2\n{}", "0 0 0\n".repeat(8))).unwrap();
    plan.set_display_domain(&cube, &cube);
    let domain = plan.fingerprint("source");
    assert_ne!(scaled, domain);
    let shared = Arc::new(cube);
    plan.set_shared_display_domain(&shared, &shared);
    assert_eq!(domain, plan.fingerprint("source"));
    assert_eq!(
        Arc::strong_count(&shared),
        3,
        "plan must retain shared lattices, not copy entries"
    );
    plan.set_neighbourhood(
        Arc::new(vec![[0.1; 4]; 2]),
        darkroom_index::color_engine::plan::PhotoTones::neutral(),
    );
    let blurred = plan.fingerprint("source");
    assert_ne!(domain, blurred);
    plan.set_neighbourhood(
        Arc::new(vec![[0.2; 4]; 2]),
        darkroom_index::color_engine::plan::PhotoTones::neutral(),
    );
    assert_ne!(blurred, plan.fingerprint("source"));
}

#[test]
fn gpu_color_pipeline_contracts() {
    // Deliberately fail rather than silently skip on hosts without a GPU.
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("GPU required for v3 contracts");
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits.clone(),
        ..Default::default()
    }))
    .unwrap();
    let context = GpuContext {
        device: Arc::new(device),
        queue: Arc::new(queue),
        limits,
        display: Arc::new(Mutex::new(None)),
    };
    let engine = ColorEngine::new(context.clone()).unwrap();
    a_pale_sky_exposed_on_screen_values_keeps_its_colour(&engine);
    // Every development sidecar version must reach the same v3 application path.
    let directory = tempfile::tempdir().unwrap();
    let photo = directory.path().join("migration.png");
    ImageBuffer::from_fn(32, 24, |x, y| Rgba([x as u8 * 7, y as u8 * 9, 80, 255]))
        .save(&photo)
        .unwrap();
    let state = darkroom_index::AppState::default();
    let path = photo.to_str().unwrap();
    let reference_edits = serde_json::json!({"processVersion":3,"toneMapper":"resolve","highlights":-70,"shadows":80});
    let reference = darkroom_index::color_engine::application::render_file(
        &context,
        &state,
        path,
        &reference_edits,
        Some(32),
    )
    .unwrap();
    for version in [
        serde_json::Value::Null,
        serde_json::json!(1),
        serde_json::json!(2),
    ] {
        let mut old = reference_edits.clone();
        old["processVersion"] = version;
        old["toneMapper"] = serde_json::json!("basic");
        let migrated = darkroom_index::color_engine::application::render_file(
            &context,
            &state,
            path,
            &old,
            Some(32),
        )
        .unwrap();
        assert_eq!(migrated.encoded_srgb, reference.encoded_srgb);
    }
    // v3 only: a photo that saved one of the previous engine's tone
    // mappers renders exactly as v3 renders it.
    for mapper in ["basic", "agx", "filmic"] {
        let mut old = reference_edits.clone();
        old["toneMapper"] = serde_json::json!(mapper);
        let rendered = darkroom_index::color_engine::application::render_file(
            &context,
            &state,
            path,
            &old,
            Some(32),
        )
        .unwrap();
        assert_eq!(rendered.encoded_srgb, reference.encoded_srgb, "{mapper}");
    }
    let plan = RenderPlan::build(config()).unwrap();
    // Cross the 65536-pixel chunk boundary, with distinct RGB and straight alpha.
    let input = ImageBuffer::from_fn(257, 257, |x, y| {
        Rgba([
            x as f32 / 256.0,
            y as f32 / 256.0,
            ((x + y) % 257) as f32 / 256.0,
            0.64,
        ])
    });
    let result = engine.render(&input, &plan, true).unwrap();
    for (a, b) in input.as_raw().iter().zip(result.encoded_srgb.as_raw()) {
        assert!((a - b).abs() < 3e-6, "neutral changed {a} to {b}");
    }
    let uncaptured = engine.render(&input, &plan, false).unwrap();
    assert!(uncaptured.stages.is_none());
    assert_eq!(uncaptured.encoded_srgb, result.encoded_srgb);
    // Chunk boundaries must not change a pixel. The production chunk holds a
    // whole preview, so force boundaries — including awkward, non-row-aligned
    // ones — with engines that use small chunks, in every readback mode.
    let mut graded_plan_config = config();
    graded_plan_config.controls.tone.exposure = 0.7;
    graded_plan_config.controls.saturation = 30.0;
    // Vignette and grain depend on where a pixel is, so they are what proves
    // each chunk knows its true position in the frame.
    graded_plan_config.controls.effects.vignette_amount = -60.0;
    graded_plan_config.controls.effects.grain_amount = 60.0;
    let mut graded_plan = RenderPlan::build(graded_plan_config).unwrap();
    graded_plan.set_render_scale(0.5);
    let reference = engine.render(&input, &graded_plan, true).unwrap();
    let reference_graded = engine.render_graded(&input, &graded_plan).unwrap();
    for pixels in [1000, 4096, 65536] {
        let small = ColorEngine::new(context.clone())
            .unwrap()
            .with_chunk_pixels(pixels);
        let chunked = small.render(&input, &graded_plan, true).unwrap();
        assert_eq!(
            chunked.encoded_srgb, reference.encoded_srgb,
            "{pixels}-pixel chunks changed output"
        );
        assert_eq!(
            chunked.stages.as_ref().unwrap().graded,
            reference.stages.as_ref().unwrap().graded,
            "{pixels}-pixel chunks changed the graded stage"
        );
        assert_eq!(
            small.render_graded(&input, &graded_plan).unwrap(),
            reference_graded,
            "{pixels}-pixel chunks changed graded-only readback"
        );
    }
    assert_eq!(
        reference_graded,
        reference.stages.unwrap().graded,
        "graded-only readback disagrees with the full capture"
    );
    let preview = result.preview_rgba8();
    let export = result.export_rgba16().into_rgba16();
    for (a, b) in preview.as_raw().iter().zip(export.as_raw()) {
        assert!((*a as f32 - *b as f32 / 257.0).abs() <= 0.501);
    }
    // Eight-bit display encoding: dither must break the plateaus that plain
    // rounding leaves in a slow ramp, without moving the average off the
    // value it is encoding.
    {
        let mut ramp = config();
        ramp.source.transfer = Transfer::Linear;
        ramp.output_rendering = OutputRendering::DisplayGamutV2;
        let shallow = ImageBuffer::from_fn(256, 8, |x, _| {
            let v = 0.2 + x as f32 * (0.01 / 256.0);
            Rgba([v, v, v, 1.0])
        });
        let frame = engine
            .render(&shallow, &RenderPlan::build(ramp).unwrap(), false)
            .unwrap();
        let run = |image: &image::RgbaImage| {
            let mut longest = 1;
            let mut current = 1;
            let row: Vec<u8> = (0..image.width())
                .map(|x| image.get_pixel(x, 0)[0])
                .collect();
            for pair in row.windows(2) {
                current = if pair[0] == pair[1] { current + 1 } else { 1 };
                longest = longest.max(current);
            }
            longest
        };
        let plain = frame.preview_rgba8();
        let dithered = frame.display_rgba8();
        assert!(
            run(&dithered) * 4 < run(&plain),
            "dither left the banding in place: {} vs {}",
            run(&dithered),
            run(&plain)
        );
        let mean = |image: &image::RgbaImage| {
            image.pixels().map(|p| p[0] as f64).sum::<f64>() / image.pixels().len() as f64
        };
        assert!(
            (mean(&dithered) - mean(&plain)).abs() < 0.25,
            "dither shifted the average: {} vs {}",
            mean(&dithered),
            mean(&plain)
        );
        for (a, d) in plain.as_raw().iter().zip(dithered.as_raw()) {
            assert!(
                a.abs_diff(*d) <= 1,
                "dither moved a pixel more than one level: {a} -> {d}"
            );
        }
        assert_eq!(
            dithered,
            frame.display_rgba8(),
            "display dither must be deterministic"
        );
    }
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba16(export.clone())
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let decoded = image::load_from_memory(png.get_ref()).unwrap();
    assert_eq!(decoded.color(), image::ColorType::Rgba16);
    assert_eq!(decoded.into_rgba16(), export);
    let mut tagged = Vec::new();
    result.write_srgb_png(&mut tagged, true).unwrap();
    let roundtrip = darkroom_index::color_engine::input::decode_profiled_photo(&tagged).unwrap();
    assert!(roundtrip.provenance.profile_hash.is_some());
    let mut roundtrip_config = config();
    roundtrip_config.source = roundtrip.color;
    let rerendered = engine
        .render(
            &roundtrip.pixels,
            &RenderPlan::build(roundtrip_config).unwrap(),
            false,
        )
        .unwrap();
    for (a, b) in result
        .encoded_srgb
        .as_raw()
        .iter()
        .zip(rerendered.encoded_srgb.as_raw())
    {
        assert!((a - b).abs() < 5e-5, "profile roundtrip mismatch {a} {b}");
    }

    let mut scene = config();
    scene.source.transfer = Transfer::Linear;
    scene.source.reference = ReferenceDomain::Scene;
    scene.output_rendering = OutputRendering::SceneShoulderV1;
    scene.controls.tone.exposure = 1.0;
    let ramp = ImageBuffer::from_fn(1025, 1, |x, _| {
        let v = x as f32 / 128.0;
        Rgba([v, v, v, 1.0])
    });
    let rendered = engine
        .render(&ramp, &RenderPlan::build(scene.clone()).unwrap(), true)
        .unwrap();
    let stages = rendered.stages.as_ref().unwrap();
    // Exposure takes each tone where Lightroom's does: its table, read by
    // the tone before exposure, gives the exposed tone, on all three
    // channels alike (greys stay grey).
    let enc = |v: f32| spaces::encode_intermediate(v.max(0.0) as f64) as f32;
    let dec = |v: f32| spaces::decode(v as f64, Transfer::DavinciIntermediate) as f32;
    let shaped = |v: f32| {
        use darkroom_index::color_engine::tone_zones_table::{EXPOSURE, KNOTS};
        if v * 2.0 <= 1e-6 {
            return v * 2.0;
        }
        let x = enc(v).clamp(0.0, 1.0) * (KNOTS - 1) as f32;
        let i = (x.floor() as usize).min(KNOTS - 2);
        let f = x - i as f32;
        let d = EXPOSURE[i][0] * (1.0 - f) + EXPOSURE[i + 1][0] * f;
        dec(enc(v) + d).max(0.0)
    };
    for (working, graded) in stages.working.pixels().zip(stages.graded.pixels()) {
        for c in 0..3 {
            let want = shaped(working[c]);
            assert!(
                (graded[c] - want).abs() < 2e-4 * want.max(1.0),
                "exposure: {} -> {} (want {})",
                working[c],
                graded[c],
                want
            );
        }
    }
    // Far above display white stays above it (Lightroom's highlight
    // protection holds the top back, but never clips it).
    let top = stages.graded.get_pixel(1024, 0)[0];
    assert!(top > 2.0, "far above white came out at {top}");
    // (Within float rounding: the shoulder settles on white to about 1e-6.)
    let mut previous = 0.0;
    for p in rendered.encoded_srgb.pixels() {
        assert!(
            p[0] + 1e-5 >= previous && (0.0..=1.0).contains(&p[0]),
            "exposed ramp: {} after {previous}",
            p[0]
        );
        previous = p[0];
    }
    // Equivalent scene colors, encoded as DWG/Intermediate versus linear sRGB.
    let samples = ImageBuffer::from_fn(32, 1, |x, _| Rgba([x as f32 / 8.0 - 0.02, 0.18, 0.9, 0.5]));
    let matrix = spaces::conversion(Primaries::Srgb, Primaries::DavinciWideGamut);
    let encoded = ImageBuffer::from_fn(32, 1, |x, y| {
        let p = samples.get_pixel(x, y);
        let v = matrix * glam::DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
        Rgba([
            spaces::encode_intermediate(v.x) as f32,
            spaces::encode_intermediate(v.y) as f32,
            spaces::encode_intermediate(v.z) as f32,
            p[3],
        ])
    });
    let linear = engine
        .render(&samples, &RenderPlan::build(scene.clone()).unwrap(), true)
        .unwrap();
    scene.source.primaries = Primaries::DavinciWideGamut;
    scene.source.transfer = Transfer::DavinciIntermediate;
    let log = engine
        .render(&encoded, &RenderPlan::build(scene).unwrap(), true)
        .unwrap();
    for (a, b) in linear
        .encoded_srgb
        .as_raw()
        .iter()
        .zip(log.encoded_srgb.as_raw())
    {
        assert!((a - b).abs() < 2e-5, "source mismatch {a} {b}");
    }
    let negative = ImageBuffer::from_pixel(1, 1, Rgba([-0.1, -0.1, -0.1, 1.0]));
    // Exercise the application's output transforms, not only the original
    // architecture-test transform. Every allowed tonal extreme must preserve
    // ordering, neutral balance, alpha and finite output.
    for scene_referred in [false, true] {
        for amount in [-100.0, 0.0, 100.0] {
            let mut c = config();
            c.source.transfer = Transfer::Linear;
            c.source.reference = if scene_referred {
                ReferenceDomain::Scene
            } else {
                ReferenceDomain::Display
            };
            c.output_rendering = if scene_referred {
                OutputRendering::SceneLuminanceV1
            } else {
                OutputRendering::DisplayGamutV1
            };
            // Slider extremes, scaled as the previous engine scales them.
            c.controls.tone.contrast = amount / 100.0;
            c.controls.tone.shadows = amount / 120.0;
            c.controls.tone.highlights = -amount / 120.0;
            c.controls.tone.blacks = amount / 40.0;
            c.controls.tone.whites = -amount / 30.0;
            // A display picture carries nothing above white; scene data
            // goes to eight. (The V1 display rendering used here is a test
            // fixture and is not monotonic for greys far above white.)
            let top = if scene_referred { 512.0 } else { 2048.0 };
            let ramp = ImageBuffer::from_fn(4097, 1, |x, _| {
                let v = x as f32 / top;
                Rgba([v, v, v, 0.375])
            });
            let frame = engine
                .render(&ramp, &RenderPlan::build(c).unwrap(), true)
                .unwrap();
            let mut previous = 0.0;
            for p in frame.encoded_srgb.pixels() {
                assert!(p.0.iter().all(|v| v.is_finite()), "nonfinite tonal output");
                // 5e-5 below the running maximum: with every slider at its
                // extreme the previous engine's tone functions flatten the
                // top of the ramp to a plateau that wobbles by a few
                // millionths — a hundredth of an 8-bit level. A real reversal
                // (a key that disagrees with its pixel) is orders larger.
                assert!(
                    p[0] + 5e-5 >= previous,
                    "tonal reversal at {amount}: {previous} -> {}",
                    p[0]
                );
                assert!(
                    (p[0] - p[1]).abs() < 1e-5 && (p[1] - p[2]).abs() < 1e-5,
                    "neutral tint: {p:?}"
                );
                assert_eq!(p[3], 0.375);
                previous = previous.max(p[0]);
            }
        }
    }
    let mut exposure = config();
    exposure.controls.tone.exposure = 1.0;
    let exposed = engine
        .render(&input, &RenderPlan::build(exposure).unwrap(), true)
        .unwrap();
    let stages = exposed.stages.unwrap();
    // A gain and its shaping on all three channels of a pixel, then
    // Lightroom's colour for it: a mix toward luma of the Intermediate log
    // values, by EXPOSURE_COLOUR per stop. So each pixel is some factor f
    // on all three channels followed by that mix: hues hold as colours
    // brighten, and only their strength follows Lightroom's.
    let enc = |v: f32| spaces::encode_intermediate(v.max(0.0) as f64);
    let dec = |v: f64| spaces::decode(v, Transfer::DavinciIntermediate) as f32;
    let per_stop = darkroom_index::color_engine::plan::EXPOSURE_COLOUR[0] as f64;
    let model = |p: &Rgba<f32>, f: f32| -> [f32; 3] {
        let logged: Vec<f64> = (0..3).map(|c| enc(p[c] * f)).collect();
        let l = 0.2126 * logged[0] + 0.7152 * logged[1] + 0.0722 * logged[2];
        std::array::from_fn(|c| dec(l + (logged[c] - l) * (1.0 + per_stop)).max(0.0))
    };
    let mut checked = 0;
    for (working, graded) in stages.working.pixels().zip(stages.graded.pixels()) {
        if (0..3).all(|c| working[c] < 1e-3) {
            continue;
        }
        let y = |p: [f32; 3]| 0.274_118_5 * p[0] + 0.873_631_9 * p[1] - 0.147_750_4 * p[2];
        let out = [graded[0], graded[1], graded[2]];
        assert!(
            y(out) > y([working[0], working[1], working[2]]),
            "exposure +1 brightened {working:?} to {graded:?}"
        );
        // The factor that lands on the pixel's luminance.
        let (mut lo, mut hi) = (1.0f32, 16.0f32);
        for _ in 0..60 {
            let mid = (lo + hi) / 2.0;
            if y(model(working, mid)) < y(out) {
                lo = mid
            } else {
                hi = mid
            }
        }
        let want = model(working, lo);
        for c in 0..3 {
            assert!(
                (out[c] - want[c]).abs() < 2e-3 * want[c].max(0.05),
                "exposure changed a colour's balance: {working:?} -> {graded:?}, wanted {want:?}"
            );
        }
        checked += 1;
    }
    assert!(checked > 0);
    let mut display = config();
    display.output_rendering = OutputRendering::DisplayGamutV1;
    let identity = engine
        .render(&input, &RenderPlan::build(display).unwrap(), false)
        .unwrap();
    for (a, b) in input.as_raw().iter().zip(identity.encoded_srgb.as_raw()) {
        assert!(
            (a - b).abs() < 5e-5,
            "display gamut transform changed in-gamut input: {a} -> {b}"
        );
    }
    captured_transform_contracts(&engine);
    look_contracts(&engine);
    effects_contracts(&engine);
    channel_curve_contracts(&engine);
    application_contracts(&context);
    advanced_control_contracts(&engine);
    output_and_grading_contracts(&engine);
    let signed = engine.render(&negative, &plan, true).unwrap();
    assert!(signed.stages.unwrap().working.get_pixel(0, 0)[0] < 0.0);
    assert!(
        engine
            .render(&ImageBuffer::new(0, 0), &plan, false)
            .is_err()
    );
    assert!(
        engine
            .render(
                &ImageBuffer::from_pixel(1, 1, Rgba([f32::NAN, 0.0, 0.0, 1.0])),
                &plan,
                false
            )
            .is_err()
    );
}

/// Detail through the application path, on an image with something to act on.
fn detail_contracts(context: &GpuContext) {
    use darkroom_index::color_engine::application::render_file;
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("textured.png");
    // Soft blobs at a few scales: clarity and structure have something to find.
    ImageBuffer::from_fn(512, 256, |x, y| {
        let (fx, fy) = (x as f32, y as f32);
        let v = 0.45
            + 0.2 * (fx / 37.0).sin() * (fy / 29.0).cos()
            + 0.1 * (fx / 9.0).sin() * (fy / 11.0).sin();
        let c = (v.clamp(0.0, 1.0) * 255.0) as u8;
        Rgba([c, (c as f32 * 0.85) as u8, (c as f32 * 0.7) as u8, 255])
    })
    .save(&path)
    .unwrap();
    let path = path.to_str().unwrap();
    let state = darkroom_index::AppState::default();
    let neutral = json!({"processVersion":3,"v3":{},"masks":[]});
    let base = render_file(context, &state, path, &neutral, None).unwrap();

    // Neutral detail is exactly no detail.
    let idle = json!({"processVersion":3,"v3":{"detail":{"threshold":40}},"masks":[]});
    assert_eq!(
        render_file(context, &state, path, &idle, None)
            .unwrap()
            .encoded_srgb,
        base.encoded_srgb,
        "a threshold with no sharpening changed the image"
    );

    let clarity =
        json!({"processVersion":3,"v3":{"detail":{"clarity":80,"structure":60}},"masks":[]});
    let full = render_file(context, &state, path, &clarity, None).unwrap();
    assert_ne!(full.encoded_srgb, base.encoded_srgb, "detail had no effect");

    // The preview must show what the export will do. Radii scale with the
    // preview, so a quarter-size render should match the full render scaled
    // down — not exactly, a smaller image cannot hold the same detail, but
    // closely, and much closer than to the image without the edit.
    let preview = render_file(context, &state, path, &clarity, Some(128)).unwrap();
    let down = image::imageops::resize(
        &full.encoded_srgb,
        preview.encoded_srgb.width(),
        preview.encoded_srgb.height(),
        image::imageops::FilterType::Triangle,
    );
    let base_down = image::imageops::resize(
        &base.encoded_srgb,
        preview.encoded_srgb.width(),
        preview.encoded_srgb.height(),
        image::imageops::FilterType::Triangle,
    );
    let mean_gap = |a: &image::Rgba32FImage, b: &image::Rgba32FImage| {
        a.as_raw()
            .iter()
            .zip(b.as_raw())
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / a.as_raw().len() as f32
    };
    let to_preview = mean_gap(&preview.encoded_srgb, &down);
    let effect = mean_gap(&down, &base_down);
    assert!(
        to_preview < effect * 0.35,
        "preview does not show what the export does: preview differs by {to_preview}, the edit itself is {effect}"
    );

    // A cached detail pass must not survive a change to it.
    let stronger =
        json!({"processVersion":3,"v3":{"detail":{"clarity":100,"structure":60}},"masks":[]});
    assert_ne!(
        render_file(context, &state, path, &stronger, None)
            .unwrap()
            .encoded_srgb,
        full.encoded_srgb,
        "detail cache returned a stale result"
    );
    // Other sliders reuse it, and still take effect.
    let brighter = json!({"processVersion":3,"exposure":0.4,"v3":{"detail":{"clarity":80,"structure":60}},"masks":[]});
    assert_ne!(
        render_file(context, &state, path, &brighter, None)
            .unwrap()
            .encoded_srgb,
        full.encoded_srgb
    );

    // Grain belongs to the finished image, so it must survive the mask path
    // — where the last pass has neutral controls of its own.
    let grainy = json!({"processVersion":3,"v3":{"effects":{"grain_amount":80}},"masks":[]});
    let grainy_masked = json!({"processVersion":3,"v3":{"effects":{"grain_amount":80}},"masks":[{
        "id":"z","name":"z","visible":true,"invert":false,"opacity":0,
        "adjustments":{"exposure":0.4},
        "subMasks":[{"id":"l","type":"linear","visible":true,"mode":"additive",
            "parameters":{"startX":0,"startY":1000,"endX":100,"endY":1000,"range":1}}]
    }]});
    let with_grain = render_file(context, &state, path, &grainy, None).unwrap();
    assert_ne!(
        with_grain.encoded_srgb, base.encoded_srgb,
        "grain had no effect"
    );
    let gap = mean_gap(
        &render_file(context, &state, path, &grainy_masked, None)
            .unwrap()
            .encoded_srgb,
        &with_grain.encoded_srgb,
    );
    assert!(
        gap < 1e-4,
        "grain was lost or doubled when a mask was present: {gap}"
    );

    // Detail inside a mask. Luminance is the same quantity in any primaries,
    // so a mask covering everything must do what the global control does.
    let mut masked = json!({"processVersion":3,"v3":{},"masks":[{
        "id":"m","name":"m","visible":true,"invert":false,"opacity":100,
        "adjustments":{"v3":{"detail":{"clarity":80,"structure":60}}},
        "subMasks":[{"id":"l","type":"linear","visible":true,"mode":"additive",
            "parameters":{"startX":0,"startY":1000,"endX":100,"endY":1000,"range":1}}]
    }]});
    let local = render_file(context, &state, path, &masked, None).unwrap();
    let captured = darkroom_index::color_engine::application::render_file_with_capture(
        context, &state, path, &masked, None, true,
    )
    .unwrap();
    assert!(
        captured.encoded_srgb == local.encoded_srgb,
        "capture changed masked rendering"
    );
    let stages = captured
        .stages
        .expect("capture must include stages with active masks");
    assert_ne!(
        stages.working.get_pixel(0, 0),
        stages.graded.get_pixel(0, 0)
    );
    let gap = mean_gap(&local.encoded_srgb, &full.encoded_srgb);
    assert!(
        gap < 1e-3,
        "full-coverage mask detail differs from global detail by {gap}"
    );
    // And a mask at zero opacity does nothing.
    // Glow inside a full mask is the same light as global glow: both
    // respond to the picture as exposed, and the constant field glows evenly.
    let global_glow =
        json!({"processVersion":3,"exposure":1.6,"v3":{"effects":{"glow_amount":80}},"masks":[]});
    let mut local_glow = masked.clone();
    local_glow["exposure"] = json!(1.6);
    local_glow["masks"][0]["adjustments"] = json!({"v3":{"effects":{"glow_amount":80}}});
    let g = render_file(context, &state, path, &global_glow, None).unwrap();
    let l = render_file(context, &state, path, &local_glow, None).unwrap();
    let plain = render_file(
        context,
        &state,
        path,
        &json!({"processVersion":3,"exposure":1.6,"v3":{},"masks":[]}),
        None,
    )
    .unwrap();
    assert!(
        g.encoded_srgb.get_pixel(32, 16)[1] > plain.encoded_srgb.get_pixel(32, 16)[1] + 0.005,
        "global glow did nothing"
    );
    // Both respond to the picture as exposed.
    assert!(
        l.encoded_srgb.get_pixel(32, 16)[1] > plain.encoded_srgb.get_pixel(32, 16)[1] + 0.005,
        "full-mask glow did nothing"
    );
    // Global glow is light in the scene, so it also passes through
    // Exposure's highlight shaping, while a mask's glow is added to the
    // exposed picture; they are the same light where exposure is untouched.
    let mut global_flat = global_glow.clone();
    global_flat["exposure"] = json!(0);
    let mut local_flat = local_glow.clone();
    local_flat["exposure"] = json!(0);
    let g = render_file(context, &state, path, &global_flat, None).unwrap();
    let l = render_file(context, &state, path, &local_flat, None).unwrap();
    for (a, b) in g.encoded_srgb.as_raw().iter().zip(l.encoded_srgb.as_raw()) {
        assert!(
            (a - b).abs() < 2e-3,
            "full-mask glow differs from global glow {a} {b}"
        );
    }
    // Frame effects stay refused in a mask.
    let mut framed = masked.clone();
    framed["masks"][0]["adjustments"] = json!({"v3":{"effects":{"vignette_amount":-50}}});
    assert!(render_file(context, &state, path, &framed, None).is_err());
    masked["masks"][0]["opacity"] = json!(0);
    assert_eq!(
        render_file(context, &state, path, &masked, None)
            .unwrap()
            .encoded_srgb,
        base.encoded_srgb
    );
}

fn application_contracts(context: &GpuContext) {
    pinned_pipeline_contracts(context);
    stabilization_contracts(context);
    use darkroom_index::color_engine::application::render_file;
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("source.png");
    // Constant color makes spatial resizing independent of the color contract.
    ImageBuffer::from_pixel(64, 32, Rgba([90u8, 120, 150, 255]))
        .save(&path)
        .unwrap();
    let path = path.to_str().unwrap();
    let state = darkroom_index::AppState::default();
    let neutral = json!({"processVersion":3,"v3":{},"masks":[]});
    let exposed = json!({"processVersion":3,"exposure":0.8,"v3":{},"masks":[]});
    let base = render_file(context, &state, path, &neutral, None).unwrap();
    let full = render_file(context, &state, path, &exposed, None).unwrap();
    assert_ne!(
        base.encoded_srgb, full.encoded_srgb,
        "control change reused stale render"
    );
    let preview = render_file(context, &state, path, &exposed, Some(32)).unwrap();
    assert_eq!(preview.encoded_srgb.dimensions(), (32, 16));
    for (a, b) in preview
        .encoded_srgb
        .get_pixel(16, 8)
        .0
        .iter()
        .zip(full.encoded_srgb.get_pixel(32, 16).0)
    {
        assert!((a - b).abs() < 2e-5, "preview/export color mismatch");
    }
    let mut masked = json!({"processVersion":3,"v3":{},"masks":[{
        "id":"test","name":"full","visible":true,"invert":false,"opacity":100,
        "adjustments":{"exposure":0.8},
        "subMasks":[{"id":"linear","type":"linear","visible":true,"mode":"additive",
            "parameters":{"startX":0,"startY":1000,"endX":100,"endY":1000,"range":1}}]
    }]});
    let local = render_file(context, &state, path, &masked, None).unwrap();
    for (a, b) in local
        .encoded_srgb
        .as_raw()
        .iter()
        .zip(full.encoded_srgb.as_raw())
    {
        assert!(
            (a - b).abs() < 2e-5,
            "full mask differs from global exposure {a} {b}"
        );
    }
    masked["masks"][0]["opacity"] = json!(0);
    assert_eq!(
        render_file(context, &state, path, &masked, None)
            .unwrap()
            .encoded_srgb,
        base.encoded_srgb
    );
    // Colour range masks sample the picture before grading. On a constant
    // colour, clicking it must select the whole frame — so the result has to
    // match a global exposure — and clicking a colour that is not there must
    // select nothing at all.
    masked["masks"][0]["opacity"] = json!(100);
    masked["masks"][0]["subMasks"][0]["type"] = json!("color");
    masked["masks"][0]["subMasks"][0]["parameters"] =
        json!({"targetX": 32, "targetY": 16, "tolerance": 40});
    let ranged = render_file(context, &state, path, &masked, None).unwrap();
    for (a, b) in ranged
        .encoded_srgb
        .as_raw()
        .iter()
        .zip(full.encoded_srgb.as_raw())
    {
        assert!(
            (a - b).abs() < 2e-5,
            "a colour range mask over its own colour should match global exposure: {a} {b}"
        );
    }
    // Sampling is stable under grading: the same click with the exposure
    // already pushed must still select the same region, because the mask
    // reads the picture before the grade rather than after it.
    let mut graded = masked.clone();
    graded["exposure"] = json!(0.4);
    let a = render_file(context, &state, path, &graded, None).unwrap();
    graded["exposure"] = json!(-0.4);
    let b = render_file(context, &state, path, &graded, None).unwrap();
    assert_ne!(a.encoded_srgb, b.encoded_srgb, "grade had no effect");
    let mut elsewhere = masked.clone();
    elsewhere["masks"][0]["subMasks"][0]["parameters"] = json!({"targetX": 32, "targetY": 16, "tolerance": 40, "swatchHue": 0.0, "swatchWidth": 2.0});
    let none = render_file(context, &state, path, &elsewhere, None).unwrap();
    for (a, b) in none
        .encoded_srgb
        .as_raw()
        .iter()
        .zip(base.encoded_srgb.as_raw())
    {
        assert!(
            (a - b).abs() < 2e-5,
            "a colour range that matches nothing must change nothing: {a} {b}"
        );
    }
    detail_contracts(context);
    let mut invalid = neutral.clone();
    invalid["v3"]["revision"] = json!(999);
    assert!(render_file(context, &state, path, &invalid, None).is_err());
    use base64::Engine;
    use darkroom_index::color_engine::selection::inspect;
    let mut selecting = json!({"processVersion":3,"v3":{"ranges":[{"center":[0,0.1,0.5],"width":[45,0.2,0.5],"adjustment":[0,0,0]}]},"masks":[]});
    let picked = inspect(context, &state, path, &selecting, 0, Some([0.5, 0.5])).unwrap();
    let center = picked.center.unwrap();
    assert!(center[1] > 0.01);
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(picked.selection.split(',').nth(1).unwrap())
        .unwrap();
    let matte = image::load_from_memory(&decoded).unwrap().to_luma8();
    assert_eq!(matte.dimensions(), (64, 32));
    assert_eq!(
        matte.get_pixel(32, 16)[0],
        255,
        "sample did not select its own color"
    );
    selecting["v3"]["hue"] = json!(100);
    selecting["v3"]["ranges"][0]["adjustment"] = json!([60, 100, 100]);
    assert_eq!(
        inspect(context, &state, path, &selecting, 0, Some([0.5, 0.5]))
            .unwrap()
            .center,
        Some(center),
        "sampling moved with selective edits"
    );
    assert!(inspect(context, &state, path, &selecting, 9, None).is_err());
    assert!(inspect(context, &state, path, &selecting, 0, Some([-0.1, 0.5])).is_err());
    // Vignette and film saturation run after ranges; they must not move the
    // colour a range picker targets. Exercise the corner, not the vignette's
    // neutral centre.
    let corner = inspect(context, &state, path, &selecting, 0, Some([0.05, 0.05]))
        .unwrap()
        .center;
    selecting["v3"]["effects"] = json!({"vignette_amount":-80,"film_saturation":100});
    assert_eq!(
        inspect(context, &state, path, &selecting, 0, Some([0.05, 0.05]))
            .unwrap()
            .center,
        corner
    );
    selecting["v3"]["effects"] = json!({});

    // Replacing a source under the same name must invalidate both the
    // sampled picture and its cached image-dependent mask. Keep dimensions
    // the same, but change both its colours and file length.
    let replacement = directory.path().join("replace.png");
    ImageBuffer::from_pixel(64, 32, Rgba([200u8, 30, 30, 255]))
        .save(&replacement)
        .unwrap();
    let replacement = replacement.to_str().unwrap();
    let mut range_edit = masked.clone();
    range_edit["masks"][0]["subMasks"][0]["parameters"] =
        json!({"targetX":16,"targetY":16,"tolerance":5});
    render_file(context, &state, replacement, &range_edit, None).unwrap();
    ImageBuffer::from_fn(64, 32, |x, _| {
        if x < 32 {
            Rgba([200u8, 30, 30, 255])
        } else {
            Rgba([30u8, 30, 200, 255])
        }
    })
    .save(replacement)
    .unwrap();
    let warm = render_file(context, &state, replacement, &range_edit, None).unwrap();
    let cold = render_file(
        context,
        &darkroom_index::AppState::default(),
        replacement,
        &range_edit,
        None,
    )
    .unwrap();
    assert!(
        warm.encoded_srgb == cold.encoded_srgb,
        "replaced source reused stale range mask"
    );

    // A tone mapper is part of the ungraded sampling render too.
    range_edit["toneMapper"] = json!("filmic");
    let warm = render_file(context, &state, replacement, &range_edit, None).unwrap();
    let cold = render_file(
        context,
        &darkroom_index::AppState::default(),
        replacement,
        &range_edit,
        None,
    )
    .unwrap();
    assert!(
        warm.encoded_srgb == cold.encoded_srgb,
        "tone mapper reused stale range mask"
    );
    let divided = directory.path().join("divided.png");
    ImageBuffer::from_fn(64, 32, |x, _| {
        if x < 32 {
            Rgba([200u8, 30, 30, 255])
        } else {
            Rgba([30u8, 30, 200, 255])
        }
    })
    .save(&divided)
    .unwrap();
    let path = divided.to_str().unwrap();
    let blue = inspect(context, &state, path, &selecting, 0, Some([0.75, 0.5]))
        .unwrap()
        .center;
    selecting["crop"] = json!({"unit":"px","x":32,"y":0,"width":32,"height":32});
    assert_eq!(
        inspect(context, &state, path, &selecting, 0, Some([0.5, 0.5]))
            .unwrap()
            .center,
        blue,
        "crop misregistered sampled color"
    );
}

fn stabilization_contracts(context: &GpuContext) {
    use darkroom_index::color_engine::{
        application::{input_report, render_file},
        reference,
    };
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gradient.png");
    let ramp = ImageBuffer::from_fn(256, 128, |x, y| {
        let v = (x as f32 / 255. * 60000.) as u16;
        Rgba([v, (v as f32 * (0.8 + y as f32 / 640.)) as u16, v / 2, 65535])
    });
    ramp.save(&path).unwrap();
    let path_str = path.to_str().unwrap();
    let state = darkroom_index::AppState::default();
    let edits = json!({"processVersion":3,"toneMapper":"resolve","exposure":0.2,"shadows":25,"highlights":-30,
        "v3":{"detail":{"clarity":12,"texture":8}}});
    let first = render_file(context, &state, path_str, &edits, None).unwrap();
    let cached = render_file(context, &state, path_str, &edits, None).unwrap();
    let reopened: serde_json::Value = serde_json::from_str(&edits.to_string()).unwrap();
    let fresh = render_file(
        context,
        &darkroom_index::AppState::default(),
        path_str,
        &reopened,
        None,
    )
    .unwrap();
    assert_eq!(first.encoded_srgb, cached.encoded_srgb);
    assert_eq!(first.encoded_srgb, fresh.encoded_srgb);
    let preview = render_file(context, &state, path_str, &edits, Some(128)).unwrap();
    let down = darkroom_index::image_processing::downscale_f32_image(
        &image::DynamicImage::ImageRgba32F(first.encoded_srgb.clone()),
        128,
        128,
    )
    .to_rgba32f();
    let delta = reference::difference(&preview.encoded_srgb, &down).unwrap();
    assert!(
        delta.mean_linear_rgb < 0.01,
        "smooth spatial preview/export regression: {delta:?}"
    );
    // The 16-bit path must preserve more than an 8-bit staircase.
    let quantized = first.export_rgba16().to_rgba16();
    let levels: std::collections::HashSet<_> = quantized.pixels().map(|p| p[0]).collect();
    assert!(
        levels.len() > 256,
        "16-bit export was quantized to eight bits"
    );
    let before = input_report(&state, path_str, &edits).unwrap();
    let sidecar = dir.path().join("source.dri");
    let mut saved_edits = edits.clone();
    saved_edits["v3Input"] = before.clone();
    saved_edits["v3RawRecovery"] = json!("off");
    // Read from its text alone, an edit without one is given the classic
    // profile (a JPEG's sidecar loses it again when read as a file).
    saved_edits["v3RawProfile"] = json!("classic");
    let metadata = darkroom_index::image_processing::ImageMetadata {
        adjustments: saved_edits.clone(),
        ..Default::default()
    };
    std::fs::write(&sidecar, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
    let reopened: darkroom_index::image_processing::ImageMetadata =
        serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
    assert_eq!(reopened.adjustments, saved_edits);
    let original_time = std::fs::metadata(&path).unwrap().modified().unwrap();
    let changed = ImageBuffer::from_fn(256, 128, |x, y| *ramp.get_pixel(255 - x, y));
    changed.save(&path).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_times(std::fs::FileTimes::new().set_modified(original_time))
        .unwrap();
    let after = input_report(&state, path_str, &edits).unwrap();
    assert_ne!(
        before["provenance"]["source_hash"],
        after["provenance"]["source_hash"]
    );
    let replaced = render_file(context, &state, path_str, &edits, None).unwrap();
    let replaced_fresh = render_file(
        context,
        &darkroom_index::AppState::default(),
        path_str,
        &edits,
        None,
    )
    .unwrap();
    assert_ne!(first.encoded_srgb, replaced.encoded_srgb);
    assert_eq!(replaced.encoded_srgb, replaced_fresh.encoded_srgb);
    assert!(
        render_file(
            context,
            &state,
            path_str,
            &json!({"processVersion":3,"v3RawRecovery":"unknown"}),
            None
        )
        .is_err()
    );
    assert_eq!(before["stage_revision"], "v3-application-stages-6");
}

fn pinned_pipeline_contracts(context: &GpuContext) {
    use darkroom_index::color_engine::{application::render_file, identity};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let photo = dir.path().join("photo.png");
    ImageBuffer::from_pixel(32, 32, Rgba([80u8, 100, 120, 255]))
        .save(&photo)
        .unwrap();
    let cube = |v: f32| format!("LUT_3D_SIZE 2\n{}", format!("{v} {v} {v}\n").repeat(8));
    let input = dir.path().join("installed-input.cube");
    let output = dir.path().join("installed-output.cube");
    std::fs::write(&input, cube(0.3)).unwrap();
    std::fs::write(&output, cube(0.4)).unwrap();
    let state = darkroom_index::AppState::default();
    *state.v3_asset_dir.lock().unwrap() = Some(dir.path().join("assets"));
    *state.input_transform.lock().unwrap() = Some(input.clone());
    *state.output_transform.lock().unwrap() = Some(output.clone());
    let mut edits = json!({"processVersion":3,"exposure":0.3,"v3":{},"masks":[]});
    let path = photo.to_str().unwrap();
    let before = render_file(context, &state, path, &edits, None).unwrap();
    edits["v3Pipeline"] = serde_json::to_value(identity::pin(&state, &edits).unwrap()).unwrap();
    let pinned = render_file(context, &state, path, &edits, None).unwrap();
    assert!(
        before.encoded_srgb == pinned.encoded_srgb,
        "pinning changed pixels"
    );
    let saved = dir.path().join("edit.json");
    std::fs::write(&saved, serde_json::to_vec(&edits).unwrap()).unwrap();
    std::fs::remove_file(input).unwrap();
    std::fs::remove_file(output).unwrap();
    let reopened: serde_json::Value =
        serde_json::from_slice(&std::fs::read(saved).unwrap()).unwrap();
    let fresh = darkroom_index::AppState::default();
    *fresh.v3_asset_dir.lock().unwrap() = Some(dir.path().join("assets"));
    let after = render_file(context, &fresh, path, &reopened, None).unwrap();
    assert!(
        pinned.encoded_srgb == after.encoded_srgb,
        "reopening changed pixels"
    );
    assert_eq!(
        pinned.export_rgba16().to_rgba16(),
        after.export_rgba16().to_rgba16()
    );
    let preview = render_file(context, &fresh, path, &reopened, Some(16)).unwrap();
    assert_eq!(
        after.encoded_srgb.get_pixel(0, 0),
        preview.encoded_srgb.get_pixel(0, 0)
    );
    let mut masked = reopened.clone();
    masked["masks"] = json!([{"id":"m","name":"full","visible":true,"invert":false,"opacity":100,
        "adjustments":{"exposure":0.4},"subMasks":[{"id":"g","type":"linear","visible":true,
        "mode":"additive","parameters":{"startX":0,"startY":1000,"endX":100,"endY":1000,"range":1}}]}]);
    assert!(
        render_file(context, &fresh, path, &masked, None).is_ok(),
        "masked path used deleted installed transforms"
    );
    let asset = identity::resolve(&fresh, &reopened)
        .unwrap()
        .output
        .unwrap();
    std::fs::remove_file(asset).unwrap();
    assert!(
        render_file(context, &fresh, path, &reopened, None).is_err(),
        "missing asset silently substituted"
    );
}

/// The behaviours changed alongside the soft gamut mapper: wheels keyed to the
/// tone-mapped image, a shadow wheel that can lift black, and out-of-gamut
/// colours that stay distinguishable.
/// A curve on the tones on screen bends them exactly as drawn, white stays
/// white, and a lifted curve darkens nothing, whichever way it is rendered.
#[test]
fn a_curve_bends_the_tones_on_screen() {
    use darkroom_index::color_engine::controls::Controls;
    let engine = ColorEngine::new(gpu()).unwrap();
    let line = Controls::IDENTITY_CURVE;
    for (reference, rendering) in [
        (ReferenceDomain::Scene, OutputRendering::SceneLuminanceV2),
        (ReferenceDomain::Display, OutputRendering::DisplayGamutV2),
    ] {
        let mut c = config();
        c.source.transfer = Transfer::DavinciIntermediate;
        c.source.reference = reference;
        c.output_rendering = rendering;
        c.controls.curve_on_screen = true;
        let ramp = ImageBuffer::from_fn(2049, 1, |x, _| {
            let v = x as f32 / 2048.;
            Rgba([v, v, v, 1.])
        });
        let shown = |c: &PipelineConfig| {
            engine
                .render(&ramp, &RenderPlan::build(c.clone()).unwrap(), false)
                .unwrap()
                .encoded_srgb
        };
        let base = shown(&c);
        for curve in [
            [0., 0.35, 0.62, 0.84, 1.],
            [0., 0.15, 0.5, 0.85, 1.],
            [0., 0.12, 0.35, 0.62, 1.],
        ] {
            let mut bent = c.clone();
            bent.controls.curve = curve;
            let mut red = c.clone();
            red.controls.channel_curves = [curve, line, line];
            let mut all = c.clone();
            all.controls.channel_curves = [curve; 3];
            let (bent, red, all) = (shown(&bent), shown(&red), shown(&all));
            let lifts = curve.iter().zip(line).all(|(a, b)| *a >= b);
            let mut last = 0.;
            for (x, b) in base.pixels().enumerate() {
                let (p, q) = (bent.get_pixel(x as u32, 0), all.get_pixel(x as u32, 0));
                assert!((p[1] - q[1]).abs() < 0.004, "{rendering:?}: {p:?} {q:?}");
                assert!(p[1] >= last - 1e-4, "tones reversed at {x}");
                last = p[1];
                assert!(!lifts || p[1] >= b[1] - 0.002, "{b:?} darkened to {p:?}");
                for (k, y) in line.iter().zip(curve) {
                    assert!(
                        (b[1] - k).abs() > 0.0005 || (p[1] - y).abs() < 0.006,
                        "{rendering:?} {curve:?}: {} came out {}, not {y}",
                        b[1],
                        p[1]
                    );
                }
                let r = red.get_pixel(x as u32, 0);
                if lifts && (0.1..0.9).contains(&b[1]) {
                    assert!(r[0] > b[0], "a lifted red curve lowered red");
                }
            }
            assert!(last > 0.996, "white came out {last}");
        }
        // Saved without the marker, a curve keeps its earlier reading.
        let mut old = c.clone();
        old.controls.curve_on_screen = false;
        assert_eq!(shown(&old), base);
    }
}

/// RGB curves act per channel in DaVinci Intermediate.
fn channel_curve_contracts(engine: &ColorEngine) {
    let mut c = config();
    c.source.transfer = Transfer::Linear;
    let ramp = ImageBuffer::from_fn(1025, 1, |x, _| {
        let v = x as f32 / 256.0;
        Rgba([v, v, v, 1.0])
    });
    let graded = |c: PipelineConfig| {
        engine
            .render(&ramp, &RenderPlan::build(c).unwrap(), true)
            .unwrap()
            .stages
            .unwrap()
            .graded
    };
    let base = graded(c.clone());
    // Identity curves change nothing, bit for bit.
    c.controls.channel_curves =
        [darkroom_index::color_engine::controls::Controls::IDENTITY_CURVE; 3];
    assert_eq!(graded(c.clone()), base);
    // Lifting only the red curve lifts only red: a neutral ramp turns warm,
    // monotonically, and green and blue are untouched.
    c.controls.channel_curves[0] = [0.0, 0.32, 0.6, 0.83, 1.0];
    let warm = graded(c.clone());
    let mut last = f32::MIN;
    for (w, b) in warm.pixels().zip(base.pixels()) {
        assert!(
            (w[1] - b[1]).abs() < 1e-5 && (w[2] - b[2]).abs() < 1e-5,
            "green or blue moved"
        );
        assert!(w[0] >= b[0] - 1e-6, "a lifted curve darkened red");
        assert!(w[0] >= last - 1e-5, "red curve reversed tones");
        last = w[0];
    }
    assert!(
        warm.get_pixel(64, 0)[0] > base.get_pixel(64, 0)[0] * 1.1,
        "red was not lifted"
    );
    // Above the encoding's range the end tangent continues: no clamp.
    let top = warm.get_pixel(1024, 0)[0];
    assert!(
        top.is_finite() && top > warm.get_pixel(900, 0)[0],
        "highlights clamped by the curve"
    );
}

/// Vignette and grain: position-dependent, so they get their own checks.
fn effects_contracts(engine: &ColorEngine) {
    let grey = ImageBuffer::from_pixel(200, 100, Rgba([0.3f32, 0.3, 0.3, 1.0]));
    let render = |c: PipelineConfig| {
        let mut plan = RenderPlan::build(c).unwrap();
        plan.set_render_scale(1.0);
        engine.render(&grey, &plan, false).unwrap().encoded_srgb
    };
    let base = render(config());
    let mut dark = config();
    dark.controls.effects.vignette_amount = -70.0;
    let v = render(dark.clone());
    let (centre, corner) = (v.get_pixel(100, 50)[0], v.get_pixel(0, 0)[0]);
    assert!(
        (centre - base.get_pixel(100, 50)[0]).abs() < 1e-4,
        "vignette touched the centre"
    );
    assert!(
        corner < base.get_pixel(0, 0)[0] - 0.05,
        "vignette did not darken the corner"
    );
    // Symmetric about the centre: all four corners alike.
    for (x, y) in [(199, 0), (0, 99), (199, 99)] {
        assert!(
            (v.get_pixel(x, y)[0] - corner).abs() < 1e-3,
            "vignette not symmetric"
        );
    }
    let mut light = config();
    light.controls.effects.vignette_amount = 70.0;
    assert!(render(light).get_pixel(0, 0)[0] > base.get_pixel(0, 0)[0] + 0.05);

    // Centre: the middle brighter than it was, the corner no brighter, and
    // colour richer in the middle and quieter at the edge.
    let tinted = ImageBuffer::from_pixel(200, 100, Rgba([0.45f32, 0.3, 0.2, 1.0]));
    let render_tinted = |c: PipelineConfig| {
        let mut plan = RenderPlan::build(c).unwrap();
        plan.set_render_scale(1.0);
        engine.render(&tinted, &plan, false).unwrap().encoded_srgb
    };
    let spread = |p: &Rgba<f32>| p[0] - p[2];
    let plain = render_tinted(config());
    let mut centred = config();
    centred.controls.effects.centre = 80.0;
    let lit = render(centred.clone());
    assert!(lit.get_pixel(100, 50)[1] > base.get_pixel(100, 50)[1] + 0.01);
    let gain = |x, y| lit.get_pixel(x, y)[1] - base.get_pixel(x, y)[1];
    assert!(
        gain(0, 0) < gain(100, 50) * 0.5,
        "centre lifted the corner as much as the middle"
    );
    let c = render_tinted(centred);
    assert!(spread(c.get_pixel(100, 50)) > spread(plain.get_pixel(100, 50)));
    assert!(spread(c.get_pixel(0, 0)) < spread(plain.get_pixel(0, 0)));

    // Calibration: neutral grey stays neutral under a primary's hue shift,
    // a red leans toward orange, and the result is the previous engine's
    // formula evaluated here in linear sRGB.
    let patch = ImageBuffer::from_fn(2, 1, |x, _| {
        if x == 0 {
            Rgba([0.5f32, 0.5, 0.5, 1.0])
        } else {
            Rgba([0.8f32, 0.2, 0.15, 1.0])
        }
    });
    let mut calibrated = config();
    calibrated.controls.calibration.red_hue = 60.0;
    let cal = engine
        .render(&patch, &RenderPlan::build(calibrated).unwrap(), false)
        .unwrap()
        .encoded_srgb;
    let grey = cal.get_pixel(0, 0);
    assert!(
        (grey[0] - grey[1]).abs() < 2e-3 && (grey[1] - grey[2]).abs() < 2e-3,
        "{grey:?}"
    );
    let decode = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let encode = |v: f32| {
        if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    };
    let (r, g, b) = (decode(0.8), decode(0.2), decode(0.15));
    let h = 60.0 / 400.0;
    // Red's column of the hue matrix sends red into green by h; each row is
    // then normalised so neutrals stay neutral.
    let want = [r * (1.0 - h) / (1.0 - h), (g + r * h) / (1.0 + h), b];
    let got = cal.get_pixel(1, 0);
    for c in 0..3 {
        assert!(
            (got[c] - encode(want[c])).abs() < 3e-3,
            "calibration {c}: {got:?} vs {want:?}"
        );
    }

    // Film saturation: leaves midtone colour alone, eases it near white.
    let ramp = ImageBuffer::from_fn(2, 1, |x, _| {
        if x == 0 {
            Rgba([0.3f32, 0.18, 0.12, 1.0])
        } else {
            Rgba([1.0f32, 0.92, 0.85, 1.0])
        }
    });
    let render_ramp = |c: PipelineConfig| {
        engine
            .render(&ramp, &RenderPlan::build(c).unwrap(), false)
            .unwrap()
            .encoded_srgb
    };
    let before = render_ramp(config());
    let mut film = config();
    film.controls.effects.film_saturation = 100.0;
    let after = render_ramp(film);
    assert!((spread(after.get_pixel(0, 0)) - spread(before.get_pixel(0, 0))).abs() < 0.02);
    assert!(spread(after.get_pixel(1, 0)) < spread(before.get_pixel(1, 0)) * 0.8);

    // Grain: present, deterministic, roughly zero-mean, absent at zero.
    let mut grainy = config();
    grainy.controls.effects.grain_amount = 80.0;
    let g = render(grainy.clone());
    assert_eq!(g, render(grainy), "grain must be deterministic");
    let deltas: Vec<f32> = g
        .pixels()
        .zip(base.pixels())
        .map(|(a, b)| a[0] - b[0])
        .collect();
    let mean = deltas.iter().sum::<f32>() / deltas.len() as f32;
    let spread =
        (deltas.iter().map(|d| (d - mean).powi(2)).sum::<f32>() / deltas.len() as f32).sqrt();
    assert!(spread > 0.005, "no visible grain: {spread}");
    assert!(
        mean.abs() < spread * 0.5,
        "grain shifted the brightness: mean {mean} spread {spread}"
    );
    // Grain is colourless: the same change on every channel.
    let worst = g
        .pixels()
        .zip(base.pixels())
        .map(|(a, b)| ((a[0] - b[0]) - (a[2] - b[2])).abs())
        .fold(0f32, f32::max);
    assert!(worst < 1e-3, "grain is coloured: {worst}");
    // Grain is sized by the photograph (Lightroom's: a fraction of the short
    // edge), so a half-scale preview shows the same pattern at half the
    // pixel spacing, and, like a full-size picture shrunk, weaker per pixel.
    let grain_at = |scale: f32| {
        let (w, h) = ((2400. * scale) as u32, (1600. * scale) as u32);
        let frame = ImageBuffer::from_pixel(w, h, Rgba([0.3f32, 0.3, 0.3, 1.0]));
        let mut c = config();
        c.controls.effects.grain_amount = 80.0;
        c.controls.effects.grain_size = 100.0;
        let mut plan = RenderPlan::build(c).unwrap();
        plan.set_render_scale(scale);
        let grainy = engine.render(&frame, &plan, false).unwrap().encoded_srgb;
        let mut plan = RenderPlan::build(config()).unwrap();
        plan.set_render_scale(scale);
        let plain = engine.render(&frame, &plan, false).unwrap().encoded_srgb;
        let level = plain.get_pixel(0, 0)[0];
        (
            w,
            grainy.pixels().map(|p| p[0] - level).collect::<Vec<f32>>(),
        )
    };
    let ((fw, full), (hw, half)) = (grain_at(1.0), grain_at(0.5));
    // Half-scale pixel (x, y) covers full-resolution (2x..2x+1, 2y..2y+1).
    let (mut pairs, mut sxy, mut sxx, mut syy) = (0, 0f64, 0f64, 0f64);
    for y in (100..700).step_by(7) {
        for x in (100..1100).step_by(7) {
            let at = |x: usize, y: usize| full[y * fw as usize + x] as f64;
            let a = half[y * hw as usize + x] as f64;
            let b = (at(2 * x, 2 * y)
                + at(2 * x + 1, 2 * y)
                + at(2 * x, 2 * y + 1)
                + at(2 * x + 1, 2 * y + 1))
                / 4.;
            sxy += a * b;
            sxx += a * a;
            syy += b * b;
            pairs += 1;
        }
    }
    let correlation = sxy / (sxx * syy).sqrt();
    assert!(
        correlation > 0.8,
        "grain pattern does not follow the render scale: correlation {correlation} over {pairs}"
    );
    let std = |v: &[f32]| (v.iter().map(|d| d * d).sum::<f32>() / v.len() as f32).sqrt();
    let ratio = std(&half) / std(&full);
    assert!(
        (0.5..0.8).contains(&ratio),
        "grain at half scale should be about 0.65 of full strength: {ratio}"
    );
}

/// A transform captured from Resolve is only worth having if what runs on the
/// GPU is the transform that was captured.
fn captured_transform_contracts(engine: &ColorEngine) {
    use darkroom_index::color_engine::cube::CubeLut;
    let size = 17usize;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("captured.cube");
    // A deliberately awkward stand-in for a rendering transform: per-channel
    // curves plus cross-channel mixing, so a lookup that quietly ignored an
    // axis or transposed two of them could not pass.
    let mut text = format!("LUT_3D_SIZE {size}\n");
    let axis = |i: usize| i as f32 / (size - 1) as f32;
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                let (r, g, b) = (axis(r), axis(g), axis(b));
                text.push_str(&format!(
                    "{} {} {}\n",
                    (r * 0.8 + g * 0.2).powf(1.6),
                    (g * 0.9 + b * 0.1).powf(0.8),
                    (b * 0.7 + r * 0.3).powf(1.2)
                ));
            }
        }
    }
    std::fs::write(&path, &text).unwrap();
    let cube = CubeLut::parse(&text).unwrap();

    let mut c = config();
    c.source.transfer = Transfer::Linear;
    c.output_rendering = OutputRendering::ResolveCubeV1;
    c.output_lut = Some(path.clone());
    // A cube is required for this rendering, and forbidden for the others.
    let mut missing = c.clone();
    missing.output_lut = None;
    assert!(RenderPlan::build(missing).is_err());
    let mut stray = config();
    stray.output_lut = Some(path.clone());
    assert!(RenderPlan::build(stray).is_err());

    // Values spanning the working range, including above white and below
    // black, since the cube's domain is a log encoding of exactly that.
    let probe = ImageBuffer::from_fn(64, 1, |x, _| {
        let t = x as f32 / 63.0;
        Rgba([
            (t * 8.0).powf(2.0) - 0.01,
            0.02 + t * 1.2,
            (1.0 - t) * 3.0,
            1.0,
        ])
    });
    let rendered = engine
        .render(&probe, &RenderPlan::build(c.clone()).unwrap(), true)
        .unwrap();
    let graded = rendered.stages.as_ref().unwrap().graded.clone();
    for (working, out) in graded.pixels().zip(rendered.encoded_srgb.pixels()) {
        let logged: [f32; 3] =
            std::array::from_fn(|i| spaces::encode_intermediate(working[i] as f64) as f32);
        let want = cube.sample(logged);
        for c in 0..3 {
            // CPU input conversion and GPU display conversion must use the
            // same tetrahedra, including inside a cell.
            assert!(
                (out[c] - want[c]).abs() < 2e-6,
                "captured transform not applied as captured: {out:?} vs {want:?}"
            );
        }
    }

    // And nothing may encode after it: the cube's output is already display
    // values, so a second sRGB encode would lift the whole image.
    let flat = ImageBuffer::from_pixel(1, 1, Rgba([0.18f32, 0.18, 0.18, 1.0]));
    let out = engine
        .render(&flat, &RenderPlan::build(c).unwrap(), false)
        .unwrap();
    let logged = spaces::encode_intermediate(0.18) as f32;
    let want = cube.sample([logged; 3]);
    assert!(
        (out.encoded_srgb.get_pixel(0, 0)[0] - want[0]).abs() < 2e-6,
        "a second encode ran after the captured transform: {:?} vs {want:?}",
        out.encoded_srgb.get_pixel(0, 0)
    );
}

/// A creative LUT goes where its input exists: on display code values after
/// the rendering, on DaVinci Intermediate scene data before it, or — for a
/// film simulation — in place of the rendering. Each is checked against a
/// CPU evaluation of exactly that placement.
fn look_contracts(engine: &ColorEngine) {
    use darkroom_index::color_engine::cube::CubeLut;
    use darkroom_index::color_engine::plan::{Look, LookSpace};
    use darkroom_index::lut_processing::Lut;
    let size = 17usize;
    let axis = |i: usize| i as f32 / (size - 1) as f32;
    let build = |f: &dyn Fn([f32; 3]) -> [f32; 3]| {
        let (mut data, mut text) = (Vec::new(), format!("LUT_3D_SIZE {size}\n"));
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    let v = f([axis(r), axis(g), axis(b)]);
                    data.extend(v);
                    text.push_str(&format!("{} {} {}\n", v[0], v[1], v[2]));
                }
            }
        }
        (
            Arc::new(Lut {
                size: size as u32,
                data,
            }),
            CubeLut::parse(&text).unwrap(),
        )
    };
    let (identity, _) = build(&|c| c);
    let (awkward, reference) = build(&|[r, g, b]| {
        [
            (r * 0.8 + g * 0.2).powf(1.6),
            (g * 0.9 + b * 0.1).powf(0.8),
            (b * 0.7 + r * 0.3).powf(1.2),
        ]
    });
    let look = |lut: &Arc<Lut>, space, intensity, exposure| Look {
        lut: lut.clone(),
        space,
        intensity,
        exposure,
    };
    let probe = ImageBuffer::from_fn(64, 1, |x, _| {
        let t = x as f32 / 63.0;
        Rgba([t, (t * 7.0).fract(), 1.0 - t * 0.8, 1.0])
    });
    let render = |look: Option<Look>| {
        let mut plan = RenderPlan::build(config()).unwrap();
        if let Some(look) = look {
            plan.set_look(&look).unwrap();
        }
        engine.render(&probe, &plan, true).unwrap()
    };
    let base = render(None);
    let graded = base.stages.as_ref().unwrap().graded.clone();
    let close = |a: &[f32], b: &[f32], tolerance: f32, what: &str| {
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < tolerance, "{what}: {a:?} vs {b:?}");
        }
    };

    // An identity LUT is invisible, in either space that keeps the rendering.
    for space in [LookSpace::Display, LookSpace::Intermediate] {
        let out = render(Some(look(&identity, space, 1.0, 0.0)));
        for (a, b) in out.encoded_srgb.pixels().zip(base.encoded_srgb.pixels()) {
            close(&a.0, &b.0, 2e-4, &format!("identity {space:?}"));
        }
    }

    // Display: on the finished code values; intensity mixes with them.
    let full = render(Some(look(&awkward, LookSpace::Display, 1.0, 0.0)));
    let half = render(Some(look(&awkward, LookSpace::Display, 0.5, 0.0)));
    for ((b, f), h) in base
        .encoded_srgb
        .pixels()
        .zip(full.encoded_srgb.pixels())
        .zip(half.encoded_srgb.pixels())
    {
        let want = reference.sample([b[0], b[1], b[2]]);
        close(&f.0, &want, 4e-3, "display LUT");
        let mixed: [f32; 3] = std::array::from_fn(|c| (b[c] + want[c]) / 2.0);
        close(&h.0, &mixed, 4e-3, "display LUT at half intensity");
    }

    // Intermediate: on graded scene data, before the rendering.
    let out = render(Some(look(&awkward, LookSpace::Intermediate, 1.0, 0.0)));
    let to_srgb = spaces::conversion(Primaries::DavinciWideGamut, Primaries::Srgb);
    let encode_srgb = |v: f64| {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    };
    for (g, o) in graded.pixels().zip(out.encoded_srgb.pixels()) {
        let logged = [0, 1, 2].map(|c| spaces::encode_intermediate(g[c] as f64) as f32);
        let looked = reference.sample(logged);
        let linear = glam::DVec3::from_array(
            looked.map(|v| spaces::decode(v as f64, Transfer::DavinciIntermediate)),
        );
        let display = (to_srgb * linear).to_array().map(|v| encode_srgb(v) as f32);
        close(&o.0, &display, 4e-3, "intermediate LUT");
    }

    // F-Log2 C: the scene encoded as the camera would, in place of the
    // rendering — and the exposure setting is the camera's exposure.
    let fgamut = glam::DMat3::from_cols_array_2d(&[
        [0.51706902, 0.08861716, 0.01775004],
        [0.41293468, 0.80926315, 0.10944762],
        [0.06999630, 0.10211969, 0.87280234],
    ]) * to_srgb;
    let flog2 = |x: f64| {
        let t = x.max(0.0);
        if t >= 0.000889 {
            0.245281 * (5.555556 * t + 0.064829).log10() + 0.384316
        } else {
            8.799461 * t + 0.092864
        }
    };
    for stops in [0.0f32, 1.0] {
        let out = render(Some(look(&awkward, LookSpace::FLog2C, 1.0, stops)));
        for (g, o) in graded.pixels().zip(out.encoded_srgb.pixels()) {
            let scene = glam::DVec3::new(g[0] as f64, g[1] as f64, g[2] as f64)
                .max(glam::DVec3::ZERO)
                * 2f64.powf(stops as f64);
            let camera = (fgamut * scene).to_array().map(|v| flog2(v) as f32);
            close(&o.0, &reference.sample(camera), 4e-3, "film simulation");
        }
    }

    // A malformed lattice is refused rather than read out of bounds.
    let broken = Arc::new(Lut {
        size: 17,
        data: vec![0.0; 10],
    });
    let mut plan = RenderPlan::build(config()).unwrap();
    assert!(
        plan.set_look(&look(&broken, LookSpace::Display, 1.0, 0.0))
            .is_err()
    );
}

fn output_and_grading_contracts(engine: &ColorEngine) {
    let render = |c: PipelineConfig, image: &image::Rgba32FImage| {
        engine
            .render(image, &RenderPlan::build(c).unwrap(), false)
            .unwrap()
            .encoded_srgb
    };
    let scene = || {
        let mut c = config();
        c.source.transfer = Transfer::Linear;
        c.source.reference = ReferenceDomain::Scene;
        c.output_rendering = OutputRendering::SceneLuminanceV2;
        c
    };

    // Soft compression: in-gamut colours well inside the cube are untouched.
    let mut display = config();
    display.output_rendering = OutputRendering::DisplayGamutV2;
    let modest = ImageBuffer::from_fn(32, 1, |x, _| {
        let v = x as f32 / 64.0 + 0.1;
        Rgba([v, v * 0.8, v * 0.6, 1.0])
    });
    for (a, b) in modest
        .as_raw()
        .iter()
        .zip(render(display.clone(), &modest).as_raw())
    {
        assert!(
            (a - b).abs() < 5e-5,
            "soft mapper moved a colour inside the gamut: {a} -> {b}"
        );
    }

    // Out of gamut at one fixed lightness, so only chroma is under test.
    // Projecting lands every one of these on the same gamut shell; the point
    // of compressing is that they stay apart.
    let hue = 0.6f64;
    let sweep = ImageBuffer::from_fn(6, 1, |x, _| {
        let chroma = 0.16 + x as f64 * 0.03;
        let rgb = spaces::rgb_from_oklab(
            Primaries::Srgb,
            glam::DVec3::new(0.62, chroma * hue.cos(), chroma * hue.sin()),
        );
        Rgba([rgb.x as f32, rgb.y as f32, rgb.z as f32, 1.0])
    });
    let mut linear = config();
    linear.source.transfer = Transfer::Linear;
    let separation = |rendering| {
        let mut c = linear.clone();
        c.output_rendering = rendering;
        let out = render(c, &sweep);
        let pixels: Vec<_> = out.pixels().map(|p| p.0).collect();
        pixels
            .windows(2)
            .map(|w| (0..3).fold(0.0f32, |m, c| m.max((w[1][c] - w[0][c]).abs())))
            .collect::<Vec<f32>>()
    };
    let soft = separation(OutputRendering::DisplayGamutV2);
    let hard = separation(OutputRendering::DisplayGamutV1);
    let smallest = |g: &[f32]| g.iter().fold(f32::MAX, |m, v| m.min(*v));
    let largest = |g: &[f32]| g.iter().fold(0.0f32, |m, v| m.max(*v));
    // Total separation is the wrong measure: the hard projection inflates it
    // with one big jump at the boundary and then flattens. What matters is
    // that every neighbouring pair stays apart, and that no pair jumps.
    assert!(
        smallest(&soft) > 1.0 / 255.0,
        "soft mapper made neighbouring out-of-gamut colours indistinguishable: {soft:?}"
    );
    assert!(
        smallest(&hard) < 1.0 / 255.0,
        "hard projection no longer collapses; this contract is measuring nothing: {hard:?}"
    );
    assert!(
        largest(&soft) < largest(&hard),
        "soft mapper kept the projection's discontinuity: {soft:?} vs {hard:?}"
    );

    // The shadow wheel's lightness must reach pure black; its tint must not.
    let black = ImageBuffer::from_pixel(1, 1, Rgba([0.0f32, 0.0, 0.0, 1.0]));
    let mut lift = scene();
    lift.controls.grading[1] = [30.0, 0.0, 100.0];
    let lifted = render(lift.clone(), &black);
    lift.controls.grading[1] = [30.0, 0.0, 40.0];
    let lifted_less = render(lift, &black);
    assert!(
        lifted.get_pixel(0, 0)[0] > lifted_less.get_pixel(0, 0)[0] + 1.0 / 255.0
            && lifted_less.get_pixel(0, 0)[0] > 1.0 / 255.0,
        "shadow wheel could not lift black: {:?}",
        lifted.get_pixel(0, 0)
    );
    let mut tint = scene();
    tint.controls.grading[1] = [30.0, 100.0, 0.0];
    let tinted = render(tint, &black);
    let p = tinted.get_pixel(0, 0).0;
    assert!(
        p[0].max(p[1]).max(p[2]) < 1e-3,
        "shadow wheel tinted pure black: {p:?}"
    );

    // Wheels follow the tone-mapped image: the same highlight wheel must act
    // on a patch that exposure has lifted into the highlights.
    let dim = ImageBuffer::from_pixel(1, 1, Rgba([0.05f32, 0.05, 0.05, 1.0]));
    let mut wheel = scene();
    wheel.controls.grading[3] = [30.0, 100.0, 0.0];
    let before = render(wheel.clone(), &dim).get_pixel(0, 0).0;
    wheel.controls.tone.exposure = 4.0;
    let after = render(wheel.clone(), &dim).get_pixel(0, 0).0;
    let tintedness = |p: [f32; 4]| (p[0] - p[2]).abs();
    assert!(
        tintedness(after) > tintedness(before) + 1e-3,
        "highlight wheel ignored the tone-mapped luminance: {before:?} -> {after:?}"
    );
}

fn advanced_control_contracts(engine: &ColorEngine) {
    use darkroom_index::color_engine::controls::ColorRange;
    let mut c = config();
    c.source.transfer = Transfer::Linear;
    let ramp = ImageBuffer::from_fn(4097, 1, |x, _| {
        let v = x as f32 / 256.;
        Rgba([v, v, v, 0.7])
    });
    for curve in [
        [0., 0.01, 0.02, 0.03, 1.],
        [0., 0.97, 0.98, 0.99, 1.],
        [0., 0.15, 0.5, 0.85, 1.],
    ] {
        c.controls.curve = curve;
        let frame = engine
            .render(&ramp, &RenderPlan::build(c.clone()).unwrap(), true)
            .unwrap();
        let graded = frame.stages.unwrap().graded;
        let mut last = 0.;
        for p in graded.pixels() {
            assert!(
                p[0] >= last - 2e-5,
                "curve reversed {curve:?}: {last} -> {}",
                p[0]
            );
            assert!(
                (p[0] - p[1]).abs() < p[0].abs() * 2e-6 + 1e-6,
                "curve tinted neutral"
            );
            last = p[0];
        }
        assert!(last > 1.01, "curve clipped highlight headroom: {curve:?}");
    }
    c.controls.curve = [0., 0.5, 0.2, 0.75, 1.];
    assert!(RenderPlan::build(c.clone()).is_err());
    c.controls.curve = [0., 0.25, 0.5, 0.75, 1.];
    let range = ColorRange {
        center: [0., 0.1, 0.65],
        width: [40., 0.2, 0.5],
        adjustment: [30., 40., 0.],
    };
    let rgb_from_hue = |h: f64| {
        let a = 0.1 * h.to_radians().cos();
        let b = 0.1 * h.to_radians().sin();
        let l = (0.65 + 0.3963377774 * a + 0.2158037573 * b).powi(3);
        let m = (0.65 - 0.1055613458 * a - 0.0638541728 * b).powi(3);
        let s = (0.65 - 0.0894841775 * a - 1.2914855480 * b).powi(3);
        Rgba([
            (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s) as f32,
            (-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s) as f32,
            (-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s) as f32,
            1.,
        ])
    };
    let samples = ImageBuffer::from_fn(3, 1, |x, _| rgb_from_hue([359.99, 0.01, 180.][x as usize]));
    let neutral = engine
        .render(&samples, &RenderPlan::build(c.clone()).unwrap(), true)
        .unwrap();
    c.controls.ranges = vec![range.clone()];
    let adjusted = engine
        .render(&samples, &RenderPlan::build(c.clone()).unwrap(), true)
        .unwrap();
    let graded = &adjusted.stages.as_ref().unwrap().graded;
    for ch in 0..3 {
        assert!(
            (graded.get_pixel(0, 0)[ch] - graded.get_pixel(1, 0)[ch]).abs() < 0.0002,
            "hue seam"
        );
        assert!(
            (graded.get_pixel(2, 0)[ch]
                - neutral.stages.as_ref().unwrap().graded.get_pixel(2, 0)[ch])
                .abs()
                < 2e-6,
            "unselected hue changed"
        );
    }
    assert!(
        (graded.get_pixel(0, 0)[0] - neutral.stages.as_ref().unwrap().graded.get_pixel(0, 0)[0])
            .abs()
            > 0.001,
        "range had no effect"
    );
    c.controls.ranges.push(ColorRange {
        adjustment: [-20., 10., 5.],
        ..range
    });
    let before = engine
        .render(&samples, &RenderPlan::build(c.clone()).unwrap(), false)
        .unwrap();
    c.controls.ranges.reverse();
    let after = engine
        .render(&samples, &RenderPlan::build(c.clone()).unwrap(), false)
        .unwrap();
    assert_eq!(
        before.encoded_srgb, after.encoded_srgb,
        "range ordering changed pixels"
    );
    let saved = serde_json::to_vec(&c).unwrap();
    let reopened = RenderPlan::build(serde_json::from_slice(&saved).unwrap()).unwrap();
    assert_eq!(
        after.encoded_srgb,
        engine
            .render(&samples, &reopened, false)
            .unwrap()
            .encoded_srgb,
        "saved advanced controls changed output"
    );
    let gray = ImageBuffer::from_pixel(1, 1, Rgba([0.18, 0.18, 0.18, 1.]));
    let gray_result = engine.render(&gray, &reopened, false).unwrap();
    let p = gray_result.encoded_srgb.get_pixel(0, 0);
    assert!(
        (p[0] - p[1]).abs() < 2e-6 && (p[1] - p[2]).abs() < 2e-6,
        "range tinted neutral"
    );
    c.controls.ranges.push(ColorRange {
        adjustment: [0.; 3],
        ..c.controls.ranges[0].clone()
    });
    let added_neutral = engine
        .render(&samples, &RenderPlan::build(c).unwrap(), false)
        .unwrap();
    assert_eq!(
        after.encoded_srgb, added_neutral.encoded_srgb,
        "untouched range diluted existing adjustments"
    );
}

/// A patch made by the previous engine's tools is in the file's own code
/// values — that engine never colour-manages a JPEG. Composited in v3, a
/// patch identical to the photograph under it must change nothing, on a
/// wide-gamut file as much as on an sRGB one.
#[test]
fn a_patch_of_the_photo_itself_is_invisible_on_a_p3_file() {
    use base64::Engine;
    use darkroom_index::color_engine::{input::decode_profiled_photo, patches};
    let profile = "/System/Library/ColorSync/Profiles/Display P3.icc";
    if !std::path::Path::new(profile).exists() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let plain = dir.path().join("plain.png");
    let tagged = dir.path().join("p3.png");
    // Saturated colours, where P3 and sRGB disagree most.
    ImageBuffer::from_fn(16, 8, |x, _| {
        if x < 8 {
            Rgba([230u8, 40, 30, 255])
        } else {
            Rgba([20u8, 200, 60, 255])
        }
    })
    .save(&plain)
    .unwrap();
    let ok = std::process::Command::new("sips")
        .args(["--embedProfile", profile])
        .arg(&plain)
        .arg("--out")
        .arg(&tagged)
        .output()
        .is_ok_and(|o| o.status.success());
    if !ok {
        return;
    }
    let bytes = std::fs::read(&tagged).unwrap();
    // What the previous engine's tools see and write back: the code values.
    let legacy_base = image::load_from_memory(&bytes).unwrap().to_rgb8();
    let encode = |image: image::DynamicImage| {
        let mut out = std::io::Cursor::new(Vec::new());
        image.write_to(&mut out, image::ImageFormat::Png).unwrap();
        base64::engine::general_purpose::STANDARD.encode(out.into_inner())
    };
    let edits = serde_json::json!({"aiPatches": [{
        "id": "p", "visible": true, "opacity": 100, "feather": 0,
        "patchData": {
            "color": encode(image::DynamicImage::ImageRgb8(legacy_base.clone())),
            "mask": encode(image::DynamicImage::ImageLuma8(image::GrayImage::from_pixel(16, 8, image::Luma([255])))),
            "encoding": "linear"
        }
    }]});
    let frame = decode_profiled_photo(&bytes).unwrap();
    let mut patched = frame.pixels.clone();
    patches::composite(
        &mut patched,
        &edits,
        &frame.color,
        frame.source_profile.as_deref(),
        None,
        None,
    )
    .unwrap();
    for (a, b) in frame.pixels.pixels().zip(patched.pixels()) {
        for c in 0..3 {
            assert!(
                (a[c] - b[c]).abs() < 2e-3,
                "a patch of the photograph itself changed it: {a:?} -> {b:?}"
            );
        }
    }
}

/// The four tone zones (Blacks, Shadows, Highlights, Whites): each moves only
/// its own part of the tonal range, exactly as tone_zones_table says, applied
/// in order; middle grey never moves; a zone moves a colour by one gain on
/// all channels (hues kept; a neutral fill where no gain can reach, pure
/// black under a Blacks lift), or, where Lightroom's colour calls for it
/// (ZONE_STYLE), each channel along the zone's curve on its own; and
/// no combination of sliders reverses tones. Without a neighbourhood the key
/// is the pixel's own luminance, so a grey ramp reads the tables back.
#[test]
fn tone_sliders_are_the_tone_zones() {
    tone_zones_on_greys();
    tone_zones_on_colour();
    saturation_is_resolves_log_mix();
}

const ZONE_NAMES: [&str; 4] = ["blacks", "shadows", "highlights", "whites"];

fn zone_config(amounts: [f32; 4]) -> PipelineConfig {
    let mut c = config();
    c.source = SourceColor {
        primaries: Primaries::DavinciWideGamut,
        transfer: Transfer::Linear,
        reference: ReferenceDomain::Scene,
    };
    c.output_rendering = OutputRendering::SceneLuminanceV1;
    // The shared parser's scales: Blacks /40, Shadows and Highlights /120, Whites /30.
    c.controls.tone.blacks = amounts[0] * 100.0 / 40.0;
    c.controls.tone.shadows = amounts[1] * 100.0 / 120.0;
    c.controls.tone.highlights = amounts[2] * 100.0 / 120.0;
    c.controls.tone.whites = amounts[3] * 100.0 / 30.0;
    c
}

fn zone_table_offset(key: f32, zone: usize, amount: f32) -> f32 {
    use darkroom_index::color_engine::tone_zones_table::{CUT, CUT_HALF, KNOTS, LIFT, LIFT_HALF};
    if amount == 0.0 {
        return 0.0;
    }
    let (full, half) = if amount > 0.0 {
        (&LIFT, &LIFT_HALF)
    } else {
        (&CUT, &CUT_HALF)
    };
    let x = key.clamp(0.0, 1.0) * (KNOTS - 1) as f32;
    let i = (x.floor() as usize).min(KNOTS - 2);
    let f = x - i as f32;
    let at = |t: &[[f32; 4]; KNOTS]| t[i][zone] * (1.0 - f) + t[i + 1][zone] * f;
    // The tables at 50 and 100, straight between them and toward zero.
    let a = amount.abs();
    if a <= 0.5 {
        a * 2.0 * at(half)
    } else {
        at(half) + (at(full) - at(half)) * (a * 2.0 - 1.0)
    }
}

/// The target key and each zone's own offset, as the engine applies them.
fn zone_target(key: f32, amounts: [f32; 4]) -> (f32, [f32; 4]) {
    let mut k = key;
    let mut parts = [0.0; 4];
    for (z, part) in parts.iter_mut().enumerate() {
        let d = zone_table_offset(k, z, amounts[z]);
        *part = d;
        k = (k + d).max(0.0);
    }
    (k, parts)
}

fn tone_zones_on_greys() {
    let engine = ColorEngine::new(gpu()).unwrap();
    let enc = |v: f32| spaces::encode_intermediate(v.max(0.0) as f64) as f32;
    let dec = |v: f32| spaces::decode(v as f64, Transfer::DavinciIntermediate) as f32;
    // Greys along the key, black included.
    let ramp = ImageBuffer::from_fn(1025, 1, |x, _| {
        let v = dec(x as f32 / 1024.0).max(0.0);
        Rgba([v, v, v, 1.0])
    });
    let render = |amounts: [f32; 4]| {
        let plan = RenderPlan::build(zone_config(amounts)).unwrap();
        engine.render(&ramp, &plan, true).unwrap().stages.unwrap()
    };
    let neutral = render([0.0; 4]);
    for z in 0..4 {
        for amount in [-1.0f32, -0.5, 0.5, 1.0] {
            let mut amounts = [0.0; 4];
            amounts[z] = amount;
            let stages = render(amounts);
            for (i, after) in stages.graded.pixels().enumerate() {
                let key = i as f32 / 1024.0;
                let (target, _) = zone_target(key, amounts);
                let got = enc(after[1]);
                assert!(
                    (got - target).abs() < 0.002,
                    "{} {amount}: key {key:.3} went to {got:.4}, the zone says {target:.4}",
                    ZONE_NAMES[z]
                );
                assert!(
                    (after[0] - after[1]).abs() < 1e-5 && (after[2] - after[1]).abs() < 1e-5,
                    "greys stay grey"
                );
                // Each slider reaches as far as Lightroom's does (Whites lifts
                // the midtones too, Blacks reaches into them), but the far end
                // of the range stays almost where it was.
                let far = match z {
                    0 => key > 0.75,
                    1 => key > 0.85,
                    2 => key < 0.15,
                    _ => key < 0.15,
                };
                if far {
                    assert!(
                        (got - key).abs() < 0.03,
                        "{} {amount} moved key {key:.3}, at the far end of the range, to {got:.4}",
                        ZONE_NAMES[z]
                    );
                }
            }
        }
    }
    // Blacks +100 lifts pure black to a soft matte (as far as Lightroom's
    // does, from the table), filled in neutral.
    let lifted = render([1.0, 0.0, 0.0, 0.0]);
    let black = lifted.graded.get_pixel(0, 0);
    let matte = dec(zone_target(0.0, [1.0, 0.0, 0.0, 0.0]).0);
    assert!(
        matte > 0.002 && (black[1] - matte).abs() < 2e-4 && (black[0] - black[1]).abs() < 1e-6,
        "pure black under Blacks +100: {black:?}, the table says {matte}"
    );
    // Slider 0 is the identity.
    assert_eq!(neutral.working, neutral.graded);
    // No combination of sliders at any strength reverses tones.
    for combo in 0..81u32 {
        let amounts: [f32; 4] =
            std::array::from_fn(|z| [-1.0, 0.0, 1.0][((combo / 3u32.pow(z as u32)) % 3) as usize]);
        let stages = render(amounts);
        let mut previous = -1.0f32;
        for (i, p) in stages.graded.pixels().enumerate() {
            assert!(
                p[1] + 1e-6 >= previous,
                "tones reversed at {amounts:?}: key {:.4} gives {:.6} after {:.6}",
                i as f32 / 1024.0,
                p[1],
                previous
            );
            previous = previous.max(p[1]);
        }
    }
}

fn tone_zones_on_colour() {
    use darkroom_index::color_engine::plan::ZONE_STYLE;
    let engine = ColorEngine::new(gpu()).unwrap();
    let enc = |v: f64| spaces::encode_intermediate(v.max(0.0));
    let dec = |v: f64| spaces::decode(v, Transfer::DavinciIntermediate).max(0.0);
    // The zones' brightness: positive weights on the working values.
    let luminance =
        |p: &[f64]| 0.2126 * p[0].max(0.0) + 0.7152 * p[1].max(0.0) + 0.0722 * p[2].max(0.0);
    let luma = |l: &[f64]| 0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2];
    let colour = ImageBuffer::from_fn(96, 1, |x, _| {
        let v = 0.004 * 1.07f32.powi(x as i32);
        Rgba([v * 2.2, v, v * 0.35, 1.0])
    });
    for z in 0..4 {
        for amount in [-1.0f32, 1.0] {
            let mut amounts = [0.0; 4];
            amounts[z] = amount;
            let plan = RenderPlan::build(zone_config(amounts)).unwrap();
            let stages = engine.render(&colour, &plan, true).unwrap().stages.unwrap();
            for (before, after) in stages.working.pixels().zip(stages.graded.pixels()) {
                let own: Vec<f64> = (0..3).map(|c| enc(before[c] as f64)).collect();
                let own_luma = luma(&own);
                let key = enc(luminance(&[
                    before[0] as f64,
                    before[1] as f64,
                    before[2] as f64,
                ])) as f32;
                let d = zone_table_offset(key, z, amount) as f64;
                // One gain on all channels, taking the key to key + d ...
                let (from, to) = (dec(key as f64), dec(key as f64 + d));
                let gain = if from > 1e-6 {
                    (to / from).min(64.0)
                } else {
                    1.0
                };
                let fill = (to - from * gain).max(0.0);
                let together: Vec<f64> = (0..3).map(|c| before[c] as f64 * gain + fill).collect();
                // ... or each channel along the zone's curve on its own.
                let each: Vec<f64> = (0..3)
                    .map(|c| dec(own[c] + zone_table_offset(own[c] as f32, z, amount) as f64))
                    .collect();
                let per_channel = ZONE_STYLE[if amount > 0.0 { 1 } else { 2 }][z] as f64;
                let toned: Vec<f64> = (0..3)
                    .map(|c| together[c] + (each[c] - together[c]) * per_channel)
                    .collect();
                let mut logged: Vec<f64> = toned.iter().map(|&v| enc(v)).collect();
                let finish = ZONE_STYLE[3][z] as f64;
                if z == 1 && d > 0.0 && finish > 0.0 {
                    let w = finish * d / 0.169;
                    let colour = 0.48 * (1.0 + 2.09 * (0.4 - own_luma)).max(0.0);
                    let l = luma(&logged);
                    logged = logged.iter().map(|v| v + w * colour * (v - l)).collect();
                }
                if z == 2 && d != 0.0 && finish > 0.0 {
                    let w = finish * d.abs() / 0.2;
                    let colour = if d > 0.0 { -0.258 } else { -0.045 };
                    let l = luma(&logged);
                    logged = logged.iter().map(|v| v + w * colour * (v - l)).collect();
                }
                for c in 0..3 {
                    let want = dec(logged[c]) as f32;
                    assert!(
                        (after[c] - want).abs() < 2e-3 * want.max(0.01),
                        "{} {amount} channel {c}: {before:?} -> {after:?}, wanted {want}",
                        ZONE_NAMES[z]
                    );
                }
            }
        }
    }
}

/// Saturation mixes the Intermediate log values toward their Rec.709 luma by
/// 1 + slider/100: greys stay put, colour follows the formula.
fn saturation_is_resolves_log_mix() {
    let engine = ColorEngine::new(gpu()).unwrap();
    let colour = ImageBuffer::from_fn(96, 1, |x, _| {
        let v = 0.005 + x as f32 * 0.01;
        if x % 3 == 0 {
            Rgba([v, v, v, 1.0])
        } else {
            Rgba([v * 2.5, v, v * 0.3, 1.0])
        }
    });
    let enc = |v: f32| spaces::encode_intermediate(v.max(0.0) as f64);
    let dec = |v: f64| spaces::decode(v, Transfer::DavinciIntermediate) as f32;
    for slider in [-100.0f32, -50.0, 0.0, 30.0, 100.0] {
        let mut c = config();
        c.source = SourceColor {
            primaries: Primaries::DavinciWideGamut,
            transfer: Transfer::Linear,
            reference: ReferenceDomain::Scene,
        };
        c.output_rendering = OutputRendering::SceneLuminanceV1;
        c.controls.saturation = slider;
        let plan = RenderPlan::build(c).unwrap();
        let stages = engine.render(&colour, &plan, true).unwrap().stages.unwrap();
        for (before, after) in stages.working.pixels().zip(stages.graded.pixels()) {
            let logged = [enc(before[0]), enc(before[1]), enc(before[2])];
            let y = 0.2126 * logged[0] + 0.7152 * logged[1] + 0.0722 * logged[2];
            let s = 1.0 + slider as f64 / 100.0;
            for ch in 0..3 {
                let want = dec(y + (logged[ch] - y) * s).max(0.0);
                let tolerance = 1e-3 * want.max(0.01);
                assert!(
                    (after[ch] - want).abs() < tolerance,
                    "saturation {slider}: {:?} -> {:?}, channel {ch} wanted {want}",
                    before,
                    after
                );
            }
        }
    }
}

/// The strongest blues (a blue stage light) have a negative cone response in
/// Oklab, which used to swing their hue to aqua with a hard edge: the mixer's
/// Aqua turned blue lights green, and its Blue missed them.
#[test]
fn the_strongest_blues_are_still_blue() {
    let engine = ColorEngine::new(gpu()).unwrap();
    // From the edge of what an eye can see to well beyond it.
    let blues = ImageBuffer::from_fn(256, 1, |x, _| {
        let t = x as f32 / 255.0;
        Rgba([0.1 + 0.6 * t, 0.17 + 0.6 * t, 2.6 + 1.4 * t, 1.0])
    });
    let graded = |edit: &dyn Fn(&mut PipelineConfig)| {
        let mut c = config();
        c.source = SourceColor {
            primaries: Primaries::DavinciWideGamut,
            transfer: Transfer::Linear,
            reference: ReferenceDomain::Scene,
        };
        c.output_rendering = OutputRendering::SceneLuminanceV1;
        edit(&mut c);
        let plan = RenderPlan::build(c).unwrap();
        let stages = engine.render(&blues, &plan, true).unwrap().stages.unwrap();
        stages.graded
    };
    let apart = |a: &Rgba<f32>, b: &Rgba<f32>| (0..3).map(|c| (a[c] - b[c]).abs()).sum::<f32>();
    for edit in [[40.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, -100.0]] {
        let aqua = graded(&|c| c.controls.bands[4] = edit);
        for (was, now) in blues.pixels().zip(aqua.pixels()) {
            assert!(
                apart(was, now) < 0.02 * was[2],
                "Aqua {edit:?} moved blue {was:?} to {now:?}"
            );
        }
        let blue = graded(&|c| c.controls.bands[5] = edit);
        for (was, now) in blues.pixels().zip(blue.pixels()) {
            assert!(
                apart(was, now) > 0.05 * was[2],
                "Blue {edit:?} left {was:?} alone"
            );
        }
        for (x, y) in blue.pixels().zip(blue.pixels().skip(1)) {
            assert!(
                apart(x, y) < 0.06 * x[2].max(1.0),
                "Blue {edit:?} broke between {x:?} and {y:?}"
            );
        }
    }
    let grey = graded(&|c| c.controls.bands[5] = [0.0, -100.0, 0.0]);
    for (was, now) in blues.pixels().zip(grey.pixels()) {
        let spread = |p: &Rgba<f32>| p[2] - p[0].min(p[1]);
        assert!(
            now[0].min(now[1]) >= 0.0 && spread(now) < 0.35 * spread(was),
            "Blue -100 left {was:?} as {now:?}"
        );
    }
}

/// Roundness changes where a vignette falls, never how dark the frame gets:
/// at +100 it used to darken every pixel as much as the corner.
/// Grain belongs to the photograph, not to what is left of it: cropping
/// must not make it coarser or stronger. And a mask's lighting sliders act
/// as the global ones do on a photo whose Exposure has been moved.
#[test]
fn cropping_keeps_the_grain_and_exposure_keeps_masks_true() {
    use darkroom_index::color_engine::application::render_for_output;
    use serde_json::json;
    let context = gpu();
    let directory = tempfile::tempdir().unwrap();
    let photo = directory.path().join("plain.png");
    ImageBuffer::from_pixel(1800, 1200, Rgba([120u8, 120, 120, 255]))
        .save(&photo)
        .unwrap();
    let render = |path: &std::path::Path, edits: serde_json::Value| {
        let state = darkroom_index::AppState::default();
        render_for_output(&context, &state, path.to_str().unwrap(), &edits, None)
            .unwrap()
            .encoded_srgb
    };
    let spread = |crop: serde_json::Value| {
        let v = render(
            &photo,
            json!({"processVersion":3,"v3LightFrom":"photo","crop":crop,"masks":[],
                "v3":{"effects":{"grain_amount":50}}}),
        );
        let (w, h) = v.dimensions();
        let part: Vec<f32> = (0..200 * 200)
            .map(|i| v.get_pixel(w / 2 - 100 + i % 200, h / 2 - 100 + i / 200)[1])
            .collect();
        let mean = part.iter().sum::<f32>() / part.len() as f32;
        (part.iter().map(|p| (p - mean).powi(2)).sum::<f32>() / part.len() as f32).sqrt()
    };
    let whole = spread(json!(null));
    let part = spread(json!({"x":600,"y":400,"width":450,"height":300}));
    assert!(
        whole > 0.005 && (part / whole - 1.).abs() < 0.12,
        "{whole} {part}"
    );

    let busy = directory.path().join("busy.png");
    busy_photo(&busy, 900, 600);
    for slider in ["highlights", "whites"] {
        let global = json!({"processVersion":3,"exposure":1.2,slider:-70,"masks":[]});
        let inside = json!({"processVersion":3,"exposure":1.2,"masks":[{
            "id":"m","name":"m","visible":true,"invert":false,"opacity":100,
            "adjustments":{slider:-70},
            "subMasks":[{"id":"a","type":"all","visible":true,"mode":"additive",
                "parameters":{"steady":true}}]}]});
        let neither = json!({"processVersion":3,"exposure":1.2,"masks":[]});
        let [g, m, n] = [global, inside, neither].map(|e| render(&busy, e));
        let apart = |a: &ImageBuffer<Rgba<f32>, Vec<f32>>| {
            a.iter()
                .zip(g.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
        };
        assert!(
            apart(&m) < 0.35 * apart(&n),
            "{slider}: {} {}",
            apart(&m),
            apart(&n)
        );
    }
}

#[test]
fn vignette_roundness_is_a_shape() {
    let engine = ColorEngine::new(gpu()).unwrap();
    let grey = ImageBuffer::from_pixel(300, 200, Rgba([0.5f32, 0.5, 0.5, 1.0]));
    let render = |roundness: f32| {
        let mut c = config();
        c.controls.effects.vignette_amount = -70.0;
        c.controls.effects.vignette_roundness = roundness;
        c.controls.effects.vignette_shaped = true;
        let mut plan = RenderPlan::build(c).unwrap();
        plan.set_render_scale(1.0);
        engine.render(&grey, &plan, false).unwrap().encoded_srgb
    };
    let [square, plain, round] = [-100.0, 0.0, 100.0].map(render);
    let at = |v: &ImageBuffer<Rgba<f32>, Vec<f32>>, x, y| v.get_pixel(x, y)[0];
    for v in [&square, &plain, &round] {
        assert!((at(v, 150, 100) - 0.5).abs() < 2e-3, "the middle darkened");
        assert!((at(v, 0, 0) - at(&plain, 0, 0)).abs() < 0.01);
    }
    // A rectangle darkens the middle of all four sides alike; a circle, the
    // far sides more than the near ones.
    assert!((at(&square, 0, 100) - at(&square, 150, 0)).abs() < 0.02);
    assert!(at(&square, 150, 0) < at(&plain, 150, 0) - 0.02);
    assert!(at(&round, 0, 100) < at(&plain, 0, 100) - 0.02);
    assert!(at(&round, 0, 100) < at(&round, 150, 0) - 0.05);
}

fn gpu() -> GpuContext {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits.clone(),
        ..Default::default()
    }))
    .unwrap();
    GpuContext {
        device: Arc::new(device),
        queue: Arc::new(queue),
        limits,
        display: Arc::new(Mutex::new(None)),
    }
}

#[test]
fn output_space_contracts() {
    use darkroom_index::color_engine::{
        application::{render_file, render_for_output},
        config::OutputSpace,
        cube::{CubeLut, p3_output_matches, srgb_encoded_to_p3},
        identity,
    };
    use serde_json::json;
    let context = gpu();
    let dir = tempfile::tempdir().unwrap();
    let photo = dir.path().join("photo.png");
    ImageBuffer::from_fn(24, 16, |x, y| {
        Rgba([40 + x as u8 * 8, 90 + y as u8 * 6, 140, 255])
    })
    .save(&photo)
    .unwrap();
    let path = photo.to_str().unwrap();
    let cube = |v: f32| format!("LUT_3D_SIZE 2\n{}", format!("{v} {v} {v}\n").repeat(8));
    let (input, output, output_p3) = (
        dir.path().join("input.cube"),
        dir.path().join("output.cube"),
        dir.path().join("output-p3.cube"),
    );
    std::fs::write(&input, cube(0.3)).unwrap();
    std::fs::write(&output, cube(0.25)).unwrap();
    std::fs::write(&output_p3, cube(0.75)).unwrap();
    let edits = json!({"processVersion":3,"toneMapper":"resolve","v3":{}});

    // Without a P3 capture: the sRGB rendering, stored as P3.
    let state = darkroom_index::AppState::default();
    *state.v3_asset_dir.lock().unwrap() = Some(dir.path().join("assets"));
    let srgb = render_file(&context, &state, path, &edits, None).unwrap();
    assert_eq!(srgb.space, OutputSpace::Srgb);
    assert_eq!(
        render_for_output(&context, &state, path, &edits, None)
            .unwrap()
            .encoded_srgb,
        srgb.encoded_srgb,
        "sRGB is the state's default: tools and tests render sRGB"
    );
    *state.output_space.lock().unwrap() = OutputSpace::DisplayP3;
    let stored = render_for_output(&context, &state, path, &edits, None).unwrap();
    assert_eq!(stored.space, OutputSpace::DisplayP3);
    let mut converted = srgb.encoded_srgb.clone();
    srgb_encoded_to_p3(&mut converted);
    assert_eq!(
        stored.encoded_srgb, converted,
        "P3 without a capture is sRGB stored as P3"
    );
    // Thumbnails and other side renders stay sRGB whatever the setting.
    assert_eq!(
        render_file(&context, &state, path, &edits, None)
            .unwrap()
            .space,
        OutputSpace::Srgb
    );

    // With the captures installed, P3 renders through the P3 capture.
    *state.input_transform.lock().unwrap() = Some(input.clone());
    *state.output_transform.lock().unwrap() = Some(output.clone());
    *state.output_transform_p3.lock().unwrap() = Some(output_p3.clone());
    let native = render_for_output(&context, &state, path, &edits, None).unwrap();
    assert!(
        native
            .encoded_srgb
            .pixels()
            .all(|p| (p[1] - 0.75).abs() < 1e-4),
        "the P3 capture renders the picture: {:?}",
        native.encoded_srgb.get_pixel(0, 0)
    );
    *state.output_space.lock().unwrap() = OutputSpace::Srgb;
    let through_srgb = render_for_output(&context, &state, path, &edits, None).unwrap();
    assert!(
        through_srgb
            .encoded_srgb
            .pixels()
            .all(|p| (p[1] - 0.25).abs() < 1e-4)
    );
    *state.output_space.lock().unwrap() = OutputSpace::DisplayP3;

    // v3 only: a saved previous-engine tone mapper renders through the P3
    // capture like any other photo.
    let mut basic = edits.clone();
    basic["toneMapper"] = json!("basic");
    assert_eq!(
        render_for_output(&context, &state, path, &basic, None)
            .unwrap()
            .encoded_srgb,
        native.encoded_srgb
    );

    // Pinning keeps the P3 capture: removing the installed files changes nothing.
    let mut pinned_edits = edits.clone();
    pinned_edits["v3Pipeline"] =
        serde_json::to_value(identity::pin(&state, &edits).unwrap()).unwrap();
    assert!(pinned_edits["v3Pipeline"]["output_transform_p3"]["blake3"].is_string());
    let fresh = darkroom_index::AppState::default();
    *fresh.v3_asset_dir.lock().unwrap() = Some(dir.path().join("assets"));
    *fresh.output_space.lock().unwrap() = OutputSpace::DisplayP3;
    assert_eq!(
        render_for_output(&context, &fresh, path, &pinned_edits, None)
            .unwrap()
            .encoded_srgb,
        native.encoded_srgb,
        "a pinned edit renders through its pinned P3 capture"
    );

    // A P3 output capture must render greys as the sRGB one does.
    let srgb_cube = CubeLut::parse(&cube(0.25)).unwrap();
    assert!(p3_output_matches(&srgb_cube, &CubeLut::parse(&cube(0.25)).unwrap()).is_ok());
    assert!(p3_output_matches(&srgb_cube, &CubeLut::parse(&cube(0.3)).unwrap()).is_err());

    // Encoded P3 holds the same colours: white and greys stay put, sRGB red
    // becomes the less saturated P3 red it is.
    let mut samples = image::Rgba32FImage::from_fn(3, 1, |x, _| match x {
        0 => Rgba([1.0, 1.0, 1.0, 1.0]),
        1 => Rgba([0.5, 0.5, 0.5, 1.0]),
        _ => Rgba([1.0, 0.0, 0.0, 1.0]),
    });
    srgb_encoded_to_p3(&mut samples);
    let s = samples.as_raw();
    assert!((s[0] - 1.0).abs() < 1e-4 && (s[5] - 0.5).abs() < 1e-3);
    assert!(
        (s[8] - 0.9175).abs() < 2e-3 && s[9] > 0.2 && s[9] < 0.3,
        "{:?}",
        &s[8..11]
    );
}

/// A picture with texture, edges and shading everywhere.
fn busy_photo(photo: &std::path::Path, width: u32, height: u32) {
    let noise = |x: u32, y: u32, k: u32| {
        let mut h = x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B) ^ k;
        h ^= h >> 15;
        h = h.wrapping_mul(0x2545_F491);
        ((h >> 8) & 0xff) as f32 / 255.0 - 0.5
    };
    ImageBuffer::from_fn(width, height, |x, y| {
        let (fx, fy) = (x as f32, y as f32);
        let base = 0.4
            + 0.25 * (fx / 61.0).sin() * (fy / 47.0).cos()
            + 0.12 * (fx / 9.0).sin() * (fy / 13.0).sin()
            + if (x / 120 + y / 90) % 2 == 0 {
                0.1
            } else {
                -0.15
            };
        let c = |k: u32, tint: f32| {
            (((base * tint + 0.04 * noise(x, y, k)).clamp(0.0, 1.0)) * 255.0) as u8
        };
        Rgba([c(1, 1.0), c(2, 0.85), c(3, 0.7), 255])
    })
    .save(photo)
    .unwrap();
}

/// Edits that read around a pixel, or the whole picture, for the renders
/// of a part.
fn wide_reaching_edits() -> [(&'static str, serde_json::Value); 3] {
    use serde_json::json;
    let mask = json!([{
        "id":"m","name":"m","visible":true,"invert":false,"opacity":100,
        "adjustments":{"exposure":0.5,"v3":{"detail":{"clarity":40,"color_noise":30}}},
        "subMasks":[{"id":"l","type":"linear","visible":true,"mode":"additive",
            "parameters":{"startX":0,"startY":0,"endX":3600,"endY":2400,"range":600}}]
    }]);
    [
        (
            "tone, detail, vignette, grain and a mask",
            json!({"processVersion":3,"shadows":40,"highlights":-30,"contrast":20,"whites":10,
                "v3":{"detail":{"sharpening":60,"sharpen_masking":20,"clarity":30,"texture":20,
                    "color_noise":40,"luminance_noise":20,"dehaze":25},
                    "effects":{"vignette_amount":-40,"grain_amount":30}},
                "masks":mask}),
        ),
        (
            "negative Dehaze",
            json!({"processVersion":3,"blacks":-20,
                "v3":{"detail":{"dehaze":-40,"sharpening":40}},"masks":[]}),
        ),
        (
            "a whole-frame effect (glow)",
            json!({"processVersion":3,"v3":{"detail":{"sharpening":40},
                "effects":{"glow_amount":60}},"masks":[]}),
        ),
    ]
}

/// A large export is rendered in bands, which nobody can tell.
#[test]
fn an_export_in_bands_is_exactly_the_whole() {
    use darkroom_index::color_engine::application::{render_for_export, render_for_output};
    let context = gpu();
    let directory = tempfile::tempdir().unwrap();
    // The wide ones' outer bands, with a margin on one side only, are a
    // much smaller part of the picture than the bands between them.
    for (width, height) in [(4200, 6000), (7008, 2336), (6000, 4000)] {
        let photo = directory.path().join(format!("bands{width}.png"));
        busy_photo(&photo, width, height);
        let path = photo.to_str().unwrap();
        for (name, edits) in wide_reaching_edits() {
            let state = darkroom_index::AppState::default();
            let whole = render_for_output(&context, &state, path, &edits, None).unwrap();
            let export = render_for_export(&context, &state, path, &edits, whole.space)
                .unwrap_or_else(|e| panic!("{width}x{height}, {name}: {e:#}"));
            assert!(export.region.is_none(), "{name}");
            assert_eq!(export.full_size, whole.full_size, "{name}");
            assert_eq!(
                export.encoded_srgb.dimensions(),
                whole.encoded_srgb.dimensions()
            );
            let worst = export
                .encoded_srgb
                .as_raw()
                .iter()
                .zip(whole.encoded_srgb.as_raw())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1.0 / 4096.0, "{width}x{height}, {name}: {worst}");
        }
    }
}

/// A zoomed-in editor is sent only the region on screen, rendered on its own
/// with the margin its filters need. It must be exactly that part of the
/// whole picture rendered at the same size: tone controls (which read a
/// neighbourhood and the whole photo's tones), every detail control (Dehaze
/// both ways, which reads the whole photo's haze colour, and colour noise
/// reduction, which reads its noise), vignette and grain (which read where
/// the pixel is in the whole), masks, and whole-frame effects (which make it
/// render the whole and cut the region out).
#[test]
fn a_zoomed_region_is_exactly_that_part_of_the_whole() {
    use darkroom_index::color_engine::application::{render_for_output, render_region_for_output};
    let context = gpu();
    let directory = tempfile::tempdir().unwrap();
    let photo = directory.path().join("region.png");
    busy_photo(&photo, 3600, 2400);
    let path = photo.to_str().unwrap();
    for (name, edits) in wide_reaching_edits() {
        for size in [None, Some(1800)] {
            let state = darkroom_index::AppState::default();
            let whole = render_for_output(&context, &state, path, &edits, size).unwrap();
            for roi in [
                (0.4, 0.45, 0.12, 0.1),
                (0.0, 0.0, 0.1, 0.15),
                (0.9, 0.88, 0.2, 0.2),
            ] {
                let part =
                    render_region_for_output(&context, &state, path, &edits, size, roi).unwrap();
                let ((x, y, w, h), canvas) = part.region.expect("a region says where it sits");
                assert_eq!(canvas, whole.encoded_srgb.dimensions(), "{name}");
                assert_eq!(part.encoded_srgb.dimensions(), (w, h), "{name}");
                let mut worst = 0f32;
                for (dx, dy, p) in part.encoded_srgb.enumerate_pixels() {
                    let q = whole.encoded_srgb.get_pixel(x + dx, y + dy);
                    for c in 0..3 {
                        worst = worst.max((p[c] - q[c]).abs());
                    }
                }
                assert!(
                    worst < 2e-3,
                    "{name} at {size:?}, region {roi:?}: differs from the whole by {worst}"
                );
            }
        }
    }
}

/// A finished picture's Exposure works on screen values, where each channel
/// runs into white on its own. A pale sky must go to white through paler
/// skies, not through cyan, and warm sand not through yellow.
fn a_pale_sky_exposed_on_screen_values_keeps_its_colour(engine: &ColorEngine) {
    use darkroom_index::color_engine::cube::CubeLut;
    // A rendering that rolls off toward white, and its inverse, as steep by
    // white as Resolve's.
    let shown = |tone: f32| 1. - (1. - tone).max(0.).powf(2.2);
    let tone = |shown: f32| 1. - (1. - shown).powf(1. / 2.2);
    let cube = |f: &dyn Fn(f32) -> f32| {
        let mut text = String::from("LUT_3D_SIZE 33\n");
        for i in 0..33 * 33 * 33 {
            let at = [i % 33, i / 33 % 33, i / 1089].map(|v| f(v as f32 / 32.));
            text += &format!("{} {} {}\n", at[0], at[1], at[2]);
        }
        CubeLut::parse(&text).unwrap()
    };
    let (input, output) = (cube(&tone), cube(&shown));
    let codes = [[0.61, 0.72, 0.757], [0.84, 0.828, 0.78], [0.9, 0.8, 0.63]];
    let picture = ImageBuffer::from_fn(3, 1, |x, _| {
        let [r, g, b] = codes[x as usize]
            .map(|v| spaces::decode(tone(v) as f64, Transfer::DavinciIntermediate) as f32);
        Rgba([r, g, b, 1.])
    });
    // How far apart the channels are shown.
    let spread = |stops: f32| -> Vec<f32> {
        let mut c = config();
        c.source.primaries = Primaries::DavinciWideGamut;
        c.source.transfer = Transfer::Linear;
        c.controls.tone.exposure = stops;
        let mut plan = RenderPlan::build(c).unwrap();
        plan.set_display_domain(&input, &output);
        let stages = engine.render(&picture, &plan, true).unwrap().stages;
        let graded = stages.unwrap().graded;
        graded
            .pixels()
            .map(|p| {
                let v = [p[0], p[1], p[2]]
                    .map(|v| shown(spaces::encode_intermediate(v as f64).min(1.) as f32));
                v.iter().fold(0f32, |a, b| a.max(*b)) - v.iter().fold(1f32, |a, b| a.min(*b))
            })
            .collect()
    };
    let before = spread(0.);
    for stops in [0.25, 0.5, 0.75, 1., 1.5] {
        let now = spread(stops);
        for (now, before) in now.iter().zip(&before) {
            assert!(*now < before + 0.1, "at +{stops}: {now} from {before}");
        }
    }
}

/// Every colour slider at both ends, on the colours that break things: 24
/// hues at five strengths, from near black to near white, as a finished
/// picture and as a RAW on its camera profile, whose whites both stand far
/// above their other tones. Whatever a slider is asked for, a lighter shade
/// of a colour must not come out much darker than a deeper one (a lilac
/// crushed to plum, a hole in a lamp), greys must stay grey, and nothing may
/// come out broken.
/// A pixel shown (sRGB) as Oklab times 100: lightness, and two of colour.
fn seen(p: [f32; 3]) -> [f32; 3] {
    let l = p.map(|v| spaces::decode(v as f64, Transfer::Srgb));
    let lms = [
        0.4122214708 * l[0] + 0.5363325363 * l[1] + 0.0514459929 * l[2],
        0.2119034982 * l[0] + 0.6806995451 * l[1] + 0.1073969566 * l[2],
        0.0883024619 * l[0] + 0.2817188376 * l[1] + 0.6299787005 * l[2],
    ]
    .map(|v: f64| v.max(0.).cbrt());
    [
        0.2104542553 * lms[0] + 0.793617785 * lms[1] - 0.0040720468 * lms[2],
        1.9779984951 * lms[0] - 2.428592205 * lms[1] + 0.4505937099 * lms[2],
        0.0259040371 * lms[0] + 0.7827717662 * lms[1] - 0.808675766 * lms[2],
    ]
    .map(|v| v as f32 * 100.)
}
/// A rendering like Resolve's, and its exact inverse: one curve on the
/// brightest channel, as steep by white, and colours paler toward white.
struct LikeResolves {
    path: std::path::PathBuf,
    input: Arc<darkroom_index::color_engine::cube::CubeLut>,
    output: Arc<darkroom_index::color_engine::cube::CubeLut>,
    _directory: tempfile::TempDir,
}
/// The scene code (DaVinci Intermediate) `like_resolves` shows as `code`.
fn unshow(code: [f64; 3]) -> [f64; 3] {
    let linear = |v: f64| spaces::decode(v, Transfer::Srgb);
    let from_srgb = spaces::conversion(Primaries::Srgb, Primaries::DavinciWideGamut);
    let shown = code.iter().fold(0f64, |a, b| a.max(*b));
    if shown <= 0. {
        return [0.; 3];
    }
    let most = spaces::decode(
        1. - (1. - shown).powf(1. / 2.2),
        Transfer::DavinciIntermediate,
    );
    let light = code.map(|v| most * (linear(v) / linear(shown)).powf(1. / paler(shown)));
    (from_srgb * glam::DVec3::from(light))
        .to_array()
        .map(spaces::encode_intermediate)
}
fn paler(shown: f64) -> f64 {
    let t = ((shown - 0.5) / 0.5).clamp(0., 1.);
    1. - 0.3 * t * t * (3. - 2. * t)
}
fn like_resolves() -> LikeResolves {
    use darkroom_index::color_engine::cube::CubeLut;
    let srgb = |v: f64| {
        if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        }
    };
    let linear = |v: f64| spaces::decode(v, Transfer::Srgb);
    let to_srgb = spaces::conversion(Primaries::DavinciWideGamut, Primaries::Srgb);
    let show = |code: [f64; 3]| -> [f64; 3] {
        let light = to_srgb
            * glam::DVec3::from(code.map(|v| spaces::decode(v, Transfer::DavinciIntermediate)));
        let most = light.max_element();
        if most <= 0. {
            return [0.; 3];
        }
        let shown = 1. - (1. - spaces::encode_intermediate(most)).max(0.).powf(2.2);
        (light / most)
            .to_array()
            .map(|r| srgb(linear(shown) * r.max(0.).powf(paler(shown))))
    };
    let cube = |f: &dyn Fn([f64; 3]) -> [f64; 3]| {
        let mut text = String::from("LUT_3D_SIZE 65\n");
        for i in 0..65 * 65 * 65 {
            let at = f([i % 65, i / 65 % 65, i / 4225].map(|v| v as f64 / 64.));
            text += &format!("{} {} {}\n", at[0], at[1], at[2]);
        }
        text
    };
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("shown.cube");
    std::fs::write(&path, cube(&show)).unwrap();
    let input = Arc::new(CubeLut::parse(&cube(&unshow)).unwrap());
    let output = Arc::new(CubeLut::parse(&cube(&show)).unwrap());
    LikeResolves {
        path,
        input,
        output,
        _directory: directory,
    }
}

/// Lightroom's Color Mixer, number for number: one colour near the middle of
/// each band on the chart, and what Lightroom's exports made of it with that
/// band's Hue, Saturation and Luminance at -100 and +100 (sRGB, 8 bits).
#[test]
fn the_colour_mixer_is_lightrooms() {
    #[rustfmt::skip]
    const LIGHTROOM: [([u8; 3], [[u8; 3]; 6]); 8] = [
        ([128, 78, 85], [[128, 75, 100], [124, 93, 80], [98, 97, 97], [143, 8, 51], [101, 59, 65], [154, 97, 105]]),
        ([128, 98, 87], [[130, 85, 92], [120, 111, 87], [103, 102, 102], [141, 79, 44], [103, 78, 68], [152, 118, 106]]),
        ([128, 117, 89], [[137, 100, 88], [100, 123, 86], [107, 107, 107], [136, 116, 35], [97, 88, 65], [156, 144, 112]]),
        ([99, 128, 93], [[128, 124, 96], [64, 130, 114], [112, 112, 112], [59, 132, 31], [74, 99, 70], [123, 154, 117]]),
        ([51, 128, 112], [[90, 125, 87], [72, 104, 124], [108, 108, 108], [0, 134, 103], [31, 97, 84], [74, 156, 138]]),
        ([83, 103, 128], [[58, 131, 120], [119, 93, 130], [112, 112, 112], [0, 74, 131], [59, 76, 96], [108, 129, 156]]),
        ([119, 93, 128], [[85, 102, 126], [142, 90, 118], [111, 111, 111], [115, 39, 133], [91, 69, 98], [145, 117, 154]]),
        ([128, 80, 101], [[113, 83, 114], [127, 83, 88], [99, 99, 99], [144, 0, 90], [103, 62, 80], [152, 97, 121]]),
    ];
    let shown = like_resolves();
    let engine = ColorEngine::new(gpu()).unwrap();
    let picture = ImageBuffer::from_fn(9, 1, |x, _| {
        // The last is a grey, which no band may touch.
        let own = LIGHTROOM.get(x as usize).map_or([120; 3], |c| c.0);
        let [r, g, b] = unshow(own.map(|v| f64::from(v) / 255.))
            .map(|v| spaces::decode(v, Transfer::DavinciIntermediate) as f32);
        Rgba([r, g, b, 1.])
    });
    for raw in [false, true] {
        let (mut all, mut n) = (0., 0.);
        for (band, (own, theirs)) in LIGHTROOM.iter().enumerate() {
            for (slider, theirs) in theirs.iter().enumerate() {
                let mut c = config();
                c.source = SourceColor {
                    primaries: Primaries::DavinciWideGamut,
                    transfer: Transfer::Linear,
                    reference: ReferenceDomain::Scene,
                };
                c.output_rendering = OutputRendering::ResolveCubeV1;
                c.output_lut = Some(shown.path.clone());
                c.controls.bands_lightroom = true;
                c.controls.bands[band][slider / 2] = [-100., 100.][slider % 2];
                let mut plan = RenderPlan::build(c).unwrap();
                if raw {
                    plan.use_raw_tones();
                    plan.set_shown_through(&shown.input, &shown.output);
                } else {
                    plan.set_shared_display_domain(&shown.input, &shown.output);
                }
                let out = engine.render(&picture, &plan, false).unwrap().encoded_srgb;
                let ours = out.get_pixel(band as u32, 0);
                let (a, b) = (
                    seen([ours[0], ours[1], ours[2]]),
                    seen(theirs.map(|v| f32::from(v) / 255.)),
                );
                let off = (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>().sqrt();
                println!("band {band} slider {slider} (raw {raw}): {off:.1}");
                assert!(
                    off < 4.5,
                    "band {band} slider {slider} (raw {raw}): {own:?} became {:?}, Lightroom's {theirs:?}, {off:.1} off",
                    ours.0.map(|v| (v * 255.).round())
                );
                all += off;
                n += 1.;
                let grey = out.get_pixel(8, 0);
                assert!(
                    (0..3).all(|c| (grey[c] * 255. - 120.).abs() < 1.5),
                    "band {band} slider {slider} moved a grey: {grey:?}"
                );
            }
        }
        println!("raw {raw}: {} on average", all / n);
        assert!(all / n < 1.5, "raw {raw}: {} off on average", all / n);
    }
}

#[test]
fn no_slider_breaks_a_hostile_colour() {
    const STEPS: u32 = 96;
    const STRENGTHS: [f32; 5] = [0., 0.12, 0.3, 0.6, 0.95];
    const PASTEL_FALL: f32 = 6.;
    const VIVID_FALL: f32 = 8.;
    let LikeResolves {
        path,
        input,
        output,
        ..
    } = &like_resolves();
    let code = |x: u32, y: u32| -> [f32; 3] {
        let hue = (y / STRENGTHS.len() as u32) as f32 / 24. * 6.;
        let strength = STRENGTHS[y as usize % STRENGTHS.len()];
        let v = 0.02 + 0.97 * x as f32 / (STEPS - 1) as f32;
        let pure = [0., 4., 2.].map(|o| (((hue + o) % 6. - 3.).abs() - 1.).clamp(0., 1.));
        pure.map(|p| v * (1. - strength + strength * p))
    };
    let picture = ImageBuffer::from_fn(STEPS, 24 * STRENGTHS.len() as u32, |x, y| {
        let [r, g, b] = unshow(code(x, y).map(|v| v as f64))
            .map(|v| spaces::decode(v, Transfer::DavinciIntermediate) as f32);
        Rgba([r, g, b, 1.])
    });
    let engine = ColorEngine::new(gpu()).unwrap();
    let mut cases = vec![(String::from("Nothing"), Default::default())];
    for amount in [-100f32, -50., 50., 100.] {
        let mut case =
            |name: &str, set: &dyn Fn(&mut darkroom_index::color_engine::controls::Controls)| {
                let mut controls = darkroom_index::color_engine::controls::Controls::default();
                set(&mut controls);
                cases.push((format!("{name} {amount}"), controls));
            };
        case("Saturation", &|c| c.saturation = amount);
        case("Vibrance", &|c| c.vibrance = amount);
        case("Exposure", &|c| c.tone.exposure = amount / 40.);
        case("Brightness", &|c| {
            c.tone.brightness = amount / 40.;
            c.brightness_shown = true;
        });
        case("Brightness with Exposure", &|c| {
            c.tone.brightness = amount / 40.;
            c.tone.exposure = 0.5;
            c.brightness_shown = true;
        });
        for band in 0..8 {
            case(&format!("band {band} saturation"), &|c| {
                c.bands[band][1] = amount
            });
            case(&format!("band {band} luminance"), &|c| {
                c.bands[band][2] = amount
            });
            case(&format!("Lightroom's band {band} saturation"), &|c| {
                c.bands[band][1] = amount;
                c.bands_lightroom = true;
            });
            case(&format!("Lightroom's band {band} luminance"), &|c| {
                c.bands[band][2] = amount;
                c.bands_lightroom = true;
            });
        }
    }
    let mut failures = Vec::new();
    let mut lightness = std::collections::HashMap::new();
    for raw in [false, true] {
        for (name, controls) in &cases {
            let mut c = config();
            c.source = SourceColor {
                primaries: Primaries::DavinciWideGamut,
                transfer: Transfer::Linear,
                reference: ReferenceDomain::Scene,
            };
            c.output_rendering = OutputRendering::ResolveCubeV1;
            c.output_lut = Some(path.clone());
            c.controls = controls.clone();
            let mut plan = RenderPlan::build(c).unwrap();
            if raw {
                plan.use_raw_tones();
                plan.set_shown_through(input, output);
            } else {
                plan.set_shared_display_domain(input, output);
            }
            let out = engine.render(&picture, &plan, false).unwrap().encoded_srgb;
            assert!(
                out.pixels().all(|p| p.0.iter().all(|v| v.is_finite())),
                "{name} (raw {raw}) came out broken"
            );
            // How far a ramp may fall: a deep blue gives up some lightness for
            // colour, a pastel has no cause to.
            let mut worst = [(0f32, (0, 0)); 2];
            let (mut tint, mut light) = (0f32, 0f32);
            for y in 0..out.height() {
                let strength = y as usize % STRENGTHS.len();
                let mut lightest = 0f32;
                for x in 0..out.width() {
                    let p = out.get_pixel(x, y);
                    let [l, a, b] = seen([p[0], p[1], p[2]]);
                    let worst = &mut worst[usize::from(strength > 2)];
                    if lightest - l > worst.0 {
                        *worst = (lightest - l, (x, y));
                    }
                    lightest = lightest.max(l);
                    if strength == 0 {
                        tint = tint.max(a.hypot(b));
                        light += l / (STEPS * 24) as f32;
                    }
                }
            }
            // Lightroom's own Blue Luminance -100 makes a bright violet-blue
            // darker than a middling one, by about 6 on its exports. Ours does
            // by up to 12: the one place where it is known to be rougher.
            let pastel = if name == "Lightroom's band 5 luminance -100" {
                12.
            } else {
                PASTEL_FALL
            };
            for ((fall, at), limit) in worst.into_iter().zip([pastel, VIVID_FALL]) {
                if fall > limit {
                    failures.push(format!(
                        "{name} (raw {raw}): {:?} falls {fall:.1};",
                        code(at.0, at.1)
                    ));
                }
            }
            if tint > 0.5 {
                failures.push(format!("{name} (raw {raw}): greys tinted {tint:.2}"));
            }
            lightness.insert((name.clone(), raw), light);
        }
    }
    // Exposure used to switch Brightness off.
    for raw in [false, true] {
        let light = |name: &str| lightness[&(name.to_string(), raw)];
        for (dark, bright) in [
            ("Brightness -50", "Brightness 50"),
            (
                "Brightness with Exposure -50",
                "Brightness with Exposure 50",
            ),
        ] {
            let moved = light(bright) - light(dark);
            if moved < 15. {
                failures.push(format!("{bright} (raw {raw}) hardly moved: {moved}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{}",
        failures.join(
            "
"
        )
    );
}
