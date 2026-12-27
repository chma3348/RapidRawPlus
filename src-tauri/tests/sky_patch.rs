//! A replaced sky as it goes into an edit: made, stored as a patch, and put
//! back on the photo by both engines, it is what was composited; the light
//! it throws on the ground included.
use darkroom_index::{
    color_engine::{config::ReferenceDomain, input, patches},
    scene_masks::Orientation,
    sky_commands,
    sky_light::AsShown,
    sky_replace::{self, Plate, Scene, SkyReplaceOptions},
};
use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};

fn encode_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[test]
fn both_engines_show_the_sky_that_was_made() {
    let (w, h) = (480u32, 320u32);
    let ridge = |x: u32| 170.0 + 20.0 * (x as f32 / 40.0).sin();
    let photo = RgbImage::from_fn(w, h, |x, y| {
        if (y as f32) < ridge(x) {
            Rgb([150, 180, 225 - (y / 4) as u8])
        } else {
            Rgb([90 + (x % 60) as u8, 100, 70 + (y % 40) as u8])
        }
    });
    let alpha = GrayImage::from_fn(w, h, |x, y| {
        Luma([((ridge(x) - y as f32 + 0.5).clamp(0.0, 1.0) * 255.0) as u8])
    });
    let plate = DynamicImage::ImageRgb8(RgbImage::from_fn(600, 400, |x, y| {
        Rgb([
            (150 + y / 5) as u8,
            (90 + x / 10) as u8,
            (110 - y / 5) as u8,
        ])
    }));
    let mut png = std::io::Cursor::new(Vec::new());
    photo.write_to(&mut png, image::ImageFormat::Png).unwrap();
    let scene = Scene::read(&photo, &alpha);
    let plate = Plate::new(&plate);

    for (name, options) in [
        ("auto match", SkyReplaceOptions::auto_match()),
        ("as shot", SkyReplaceOptions::as_shot()),
    ] {
        let made =
            sky_replace::composite(&photo, &alpha, &scene, &plate, &options, &AsShown).unwrap();
        let wanted = sky_replace::flatten(&photo, &made, &AsShown);
        let lit = made.relight.is_some();
        let patch = sky_commands::encode_patch(made, Orientation::default(), None).unwrap();
        assert_eq!(patch["light"].is_object(), lit, "{name}");
        let edits = serde_json::json!({"aiPatches": [{
            "id": name, "visible": true, "opacity": 100, "feather": 0,
            "subMasks": [], "patchType": "sky", "patchData": patch
        }]});

        let older = darkroom_index::image_loader::composite_patches_on_image(
            &DynamicImage::ImageRgb8(photo.clone()),
            &edits,
            None,
        )
        .unwrap()
        .to_rgb8();
        let mut frame = input::decode_profiled_photo(png.get_ref()).unwrap();
        assert_eq!(frame.color.reference, ReferenceDomain::Display);
        patches::composite(
            &mut frame.pixels,
            &edits,
            &frame.color,
            frame.source_profile.as_deref(),
            None,
            None,
        )
        .unwrap();

        let gap = |pick: &dyn Fn(u32, u32) -> [f32; 3]| {
            let (mut sum, mut off) = (0.0f64, 0usize);
            for (x, y, p) in wanted.enumerate_pixels() {
                let got = pick(x, y);
                for c in 0..3 {
                    let d = (got[c] * 255.0 - p[c] as f32).abs();
                    sum += d as f64;
                    off += usize::from(d > 8.0);
                }
            }
            let all = (w * h * 3) as f64;
            (sum / all, off as f64 / all)
        };
        let older = gap(&|x, y| older.get_pixel(x, y).0.map(|v| v as f32 / 255.0));
        let v3 = gap(&|x, y| {
            let p = frame.pixels.get_pixel(x, y).0;
            [p[0], p[1], p[2]].map(encode_srgb)
        });
        // A sky is kept as a JPEG, which blurs colour a little right along a
        // hard edge; nowhere else may it differ.
        for (engine, (mean, off)) in [("older engine", older), ("v3", v3)] {
            assert!(
                mean < 1.0 && off < 0.005,
                "{name} in the {engine}: mean {mean:.2} of 255, {:.2}% well off",
                off * 100.0
            );
        }
    }
}
