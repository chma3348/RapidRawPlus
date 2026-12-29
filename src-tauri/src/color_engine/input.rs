//! Profile-aware input for the opt-in engine. Never used by legacy edits.
use super::config::{Primaries, ReferenceDomain, SourceColor, Transfer};
use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Rgba32FImage};
use moxcms::{
    ColorProfile, DataColorSpace, Layout, ProfileClass, RenderingIntent, ToneReprCurve,
    TransformOptions,
};
use serde::Serialize;
use std::io::Cursor;

#[derive(Clone, Debug, Serialize)]
pub struct InputProvenance {
    pub source_hash: String,
    pub transform_decision: String,
    pub decoder_revision: &'static str,
    pub interpretation: String,
    pub profile_hash: Option<String>,
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<serde_json::Value>,
}

/// The pixels a RAW's highlight recovery changed, as they were before it:
/// pixel index in the oriented frame, and the original linear RGB.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Unrecovered {
    pub pixels: Vec<(u32, [f32; 3])>,
}

impl Unrecovered {
    /// Put the original values back into a recovered frame.
    pub fn restore(&self, image: &mut Rgba32FImage) {
        let w = image.width();
        for (index, rgb) in &self.pixels {
            let p = image.get_pixel_mut(index % w, index / w);
            p.0[..3].copy_from_slice(rgb);
        }
    }

    /// Re-index only retained pixels, with the exact mapping used by
    /// apply_orientation. Memory and work scale with changed pixels, not area.
    pub(crate) fn oriented(
        self,
        width: u32,
        height: u32,
        orientation: rawler::decoders::Orientation,
    ) -> Self {
        if self.pixels.is_empty() {
            return self;
        }
        use rawler::decoders::Orientation::*;
        let mut result = self;
        for (index, _) in &mut result.pixels {
            let (x, y) = (*index % width, *index / width);
            let (x, y, w) = match orientation {
                Normal | Unknown => (x, y, width),
                HorizontalFlip => (width - 1 - x, y, width),
                VerticalFlip => (x, height - 1 - y, width),
                Rotate180 => (width - 1 - x, height - 1 - y, width),
                Rotate90 => (height - 1 - y, x, height),
                Rotate270 => (y, width - 1 - x, height),
                // EXIF 5 swaps x and y; EXIF 7 mirrors across the other diagonal.
                Transpose => (y, x, height),
                Transverse => (height - 1 - y, width - 1 - x, height),
            };
            *index = y * w + x;
        }
        result
    }
}

pub struct DecodedFrame {
    pub pixels: Rgba32FImage,
    /// What a RAW's highlight recovery changed, so it can be undone.
    pub unrecovered: Option<Unrecovered>,
    pub color: SourceColor,
    pub provenance: InputProvenance,
    /// The ICC profile a display-referred source was interpreted with, when
    /// it carried one. Patches made by the previous engine's tools are in
    /// the file's own code values, and need this same profile to land in
    /// the same place as the photograph under them.
    pub source_profile: Option<Vec<u8>>,
    /// A rendered picture (JPEG, HEIC…) that an installed input transform
    /// turned into scene data. The previous engine's controls, which v3 now
    /// carries, always saw such pictures as display values, and run there.
    pub rendered_origin: bool,
    /// Which captured input transform a rendered picture went through.
    pub input_domain: Option<super::cube::InputDomain>,
    /// For a RAW shown through a camera profile: the `raw_patch_scale` it
    /// had on the classic look, for patches that predate profiles.
    pub classic_patch_scale: Option<f32>,
}

impl DecodedFrame {
    /// Whether this is a finished picture taken back to scene light: a JPEG
    /// and the like, or a RAW shown through a camera profile. What was white
    /// in it is stored some eighty times brighter.
    pub fn is_finished(&self) -> bool {
        self.rendered_origin || self.classic_patch_scale.is_some()
    }
}

/// Returns straight-alpha, linear sRGB coordinates of a display-referred
/// image. Out-of-sRGB colors retain negative/above-one values until output.
/// The reference domain remains Display: a linear transfer is not scene data.
pub fn decode_profiled_photo(bytes: &[u8]) -> Result<DecodedFrame> {
    decode_profiled(bytes, true)
}

/// `own_orientation`: turn the pixels upright by the orientation this file
/// itself declares. Off for the PNG macOS hands back for a HEIC, which
/// copies the original's orientation into an eXIf chunk while leaving the
/// pixels stored as they were; the original's is applied instead, once.
fn decode_profiled(bytes: &[u8], own_orientation: bool) -> Result<DecodedFrame> {
    // HEIC, AVIF and Photoshop documents: macOS decodes them to PNG with the
    // source's ICC profile embedded, so they go through exactly the same
    // interpretation as a PNG. The PNG's pixels are not yet upright, so the
    // original file's orientation is applied afterwards — and only that.
    if let Some(extension) = crate::image_loader::system_codec_format(bytes) {
        let png = crate::image_loader::system_codec_png(bytes, extension)?;
        let mut frame = decode_profiled(&png, false)?;
        frame.provenance.source_hash = blake3::hash(bytes).to_hex().to_string();
        if let Some(orientation) = exif_orientation(bytes) {
            let mut image = DynamicImage::ImageRgba32F(frame.pixels);
            image.apply_orientation(orientation);
            frame.pixels = image.to_rgba32f();
        }
        frame.provenance.interpretation = format!(
            "{} (decoded by macOS, {extension})",
            frame.provenance.interpretation
        );
        return Ok(frame);
    }
    // JPEG XL (compact merges, and .jxl files generally): decoded by
    // jxl-oxide in the colour encoding it renders to, whose ICC profile then
    // goes through the same interpretation as any other photo's.
    if bytes.starts_with(&[0xff, 0x0a]) || bytes.starts_with(b"\0\0\0\x0cJXL \r\n\x87\n") {
        let image = jxl_oxide::JxlImage::read_with_defaults(bytes)
            .map_err(|e| anyhow::anyhow!("JPEG XL: {e}"))?;
        let icc = image.rendered_icc();
        let render = image
            .render_frame(0)
            .map_err(|e| anyhow::anyhow!("JPEG XL: {e}"))?;
        let buffer = render.image_all_channels();
        let (w, h, channels) = (
            buffer.width() as u32,
            buffer.height() as u32,
            buffer.channels(),
        );
        ensure!(channels >= 3, "JPEG XL without colour channels");
        let rgb: Vec<f32> = buffer
            .buf()
            .chunks(channels)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let image = DynamicImage::ImageRgb32F(
            image::Rgb32FImage::from_raw(w, h, rgb).context("JPEG XL pixels")?,
        );
        // (Only a PNG gets further format checks there.)
        return finish_profiled(image, Some(icc), ImageFormat::Tiff, bytes);
    }
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    // The default allocation limit is sized by pixel count, and on a small
    // TIFF it is smaller than the embedded ICC profile, which then silently
    // reads as absent — and a wide-gamut file as sRGB.
    reader.no_limits();
    // A Targa file has nothing at its start to know it by; its own reader
    // checks its header.
    if reader.format().is_none() {
        reader.set_format(ImageFormat::Tga);
    }
    let format = reader.format().context("Unrecognized photo format")?;
    // 16-bit floating-point TIFFs (frames exported from video and HDR
    // tools) are refused by the image crate's TIFF decoder; decode them with
    // the half-float reader, taking the profile and orientation from the file.
    if format == ImageFormat::Tiff
        && let Some(image) = crate::image_loader::decode_half_float_tiff(bytes)
    {
        let mut image = image;
        if own_orientation && let Some(orientation) = exif_orientation(bytes) {
            image.apply_orientation(orientation);
        }
        return finish_profiled(image, tiff_icc_profile(bytes), format, bytes);
    }
    let mut decoder = reader.into_decoder()?;
    let icc = decoder
        .icc_profile()
        .context("Cannot read embedded ICC profile")?;
    // The image crate reads a TIFF's ICC tag only when it is typed BYTE; the
    // TIFF specification types it UNDEFINED, and then it silently reports no
    // profile at all — which would misread every wide-gamut TIFF as sRGB.
    let icc = match icc {
        None if format == ImageFormat::Tiff => tiff_icc_profile(bytes),
        // These hold light itself, not values for a screen.
        None if matches!(format, ImageFormat::OpenExr | ImageFormat::Hdr) => {
            let mut linear = ColorProfile::new_srgb();
            linear.cicp = None;
            linear.red_trc = Some(ToneReprCurve::Parametric(vec![1.0]));
            linear.green_trc = linear.red_trc.clone();
            linear.blue_trc = linear.red_trc.clone();
            Some(linear.encode()?)
        }
        found => found,
    };
    if format == ImageFormat::Png {
        let png = png::Decoder::new(Cursor::new(bytes)).read_info()?;
        let info = png.info();
        ensure!(
            info.mastering_display_color_volume.is_none() && info.content_light_level.is_none(),
            "PNG HDR mastering metadata requires an explicit supported input adapter"
        );
        // A CICP tag is accepted only where it cannot mean anything the ICC
        // profile does not: alongside one, describing an SDR curve in
        // full-range RGB. macOS writes exactly that when it decodes HEIC,
        // AVIF and Photoshop files. PQ, HLG, video matrices and narrow range
        // stay refused — those are HDR or video data, not a photograph.
        if let Some(cicp) = &info.coding_independent_code_points {
            let sdr_curve = matches!(cicp.transfer_function, 1 | 4 | 6 | 8 | 13 | 14 | 15);
            ensure!(
                icc.is_some()
                    && sdr_curve
                    && cicp.matrix_coefficients == 0
                    && cicp.is_video_full_range_image,
                "PNG CICP declares HDR or video data (transfer {}, matrix {}); that needs an explicit supported input adapter",
                cicp.transfer_function,
                cicp.matrix_coefficients
            );
        }
    }
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    if own_orientation {
        image.apply_orientation(orientation);
    }
    finish_profiled(image, icc, format, bytes)
}

/// Interpret decoded pixels through the file's ICC profile (or the
/// documented sRGB fallback) into the scene-linear frame v3 works on.
fn finish_profiled(
    image: DynamicImage,
    icc: Option<Vec<u8>>,
    format: ImageFormat,
    bytes: &[u8],
) -> Result<DecodedFrame> {
    let mut warnings = vec![];
    // The profile the pixels are read through; for an Adobe RGB photo
    // without one, the standard Adobe RGB profile, carried on so patches
    // and smart previews read the file the same way.
    let mut icc = icc;
    let (profile, interpretation) = if let Some(ref data) = icc {
        (
            ColorProfile::new_from_slice(data)
                .context("Invalid ICC profile; refusing to assume sRGB")?,
            "embedded_rgb_icc",
        )
    } else {
        if format == ImageFormat::Png {
            let png = png::Decoder::new(Cursor::new(bytes)).read_info()?;
            let info = png.info();
            // Do not silently overwrite alternate gamma/chromaticity tags.
            ensure!(
                info.srgb.is_some() || (info.gama_chunk.is_none() && info.chrm_chunk.is_none()),
                "PNG declares gamma/chromaticities without an ICC or sRGB profile; cannot assume sRGB"
            );
        }
        match exif_color_space(bytes) {
            ExifColorSpace::AdobeRgb => {
                warnings.push("No embedded ICC profile: EXIF marks the photo Adobe RGB (1998), so it is read as Adobe RGB.".into());
                let data = ColorProfile::new_adobe_rgb().encode()?;
                let profile = ColorProfile::new_from_slice(&data)?;
                icc = Some(data);
                (profile, "exif_adobe_rgb")
            }
            space => {
                warnings.push(if space == ExifColorSpace::Unknown {
                    "No embedded ICC profile and EXIF says only \"uncalibrated\": read as sRGB, as other apps do.".into()
                } else {
                    "No embedded ICC profile: using the documented sRGB fallback for standard PNG/JPEG photos.".into()
                });
                (
                    ColorProfile::new_from_slice(&ColorProfile::new_srgb().encode()?)?,
                    "srgb_fallback",
                )
            }
        }
    };
    ensure!(
        profile.color_space == DataColorSpace::Rgb,
        "Only RGB ICC profiles are supported by this adapter; refusing to apply a gray/CMYK profile to decoded RGB pixels"
    );
    ensure!(
        matches!(
            profile.profile_class,
            ProfileClass::InputDevice | ProfileClass::DisplayDevice | ProfileClass::ColorSpace
        ),
        "This ICC profile is not a supported source RGB characterization"
    );
    let pixels = convert_rgb_profile(&image.to_rgba32f(), &profile)?;
    Ok(DecodedFrame {
        pixels,
        unrecovered: None,
        color: SourceColor {
            primaries: Primaries::Srgb,
            transfer: Transfer::Linear,
            reference: ReferenceDomain::Display,
        },
        provenance: InputProvenance {
            source_hash: blake3::hash(bytes).to_hex().to_string(),
            transform_decision: "profile_to_linear_srgb_display".into(),
            decoder_revision: "v3-photo-input-1-image-0.25.10-moxcms-0.8.1",
            interpretation: interpretation.into(),
            profile_hash: icc.as_ref().map(|p| blake3::hash(p).to_hex().to_string()),
            warnings,
            calibration: None,
        },
        source_profile: icc,
        rendered_origin: false,
        input_domain: None,
        classic_patch_scale: None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExifColorSpace {
    Srgb,
    AdobeRgb,
    /// "Uncalibrated" with nothing saying which space.
    Unknown,
}

/// The colour space a photo without an ICC profile declares in EXIF.
/// Cameras shooting Adobe RGB write ColorSpace "uncalibrated" (65535) and
/// say Adobe RGB through the DCF interoperability index "R03" (the DCF
/// option file rule); "R98" is sRGB. A few write ColorSpace 2 for Adobe
/// RGB. No EXIF, or no ColorSpace, is sRGB.
pub(crate) fn exif_color_space(bytes: &[u8]) -> ExifColorSpace {
    let Ok(exif) = exif::Reader::new().read_from_container(&mut Cursor::new(bytes)) else {
        return ExifColorSpace::Srgb;
    };
    let space = exif
        .get_field(exif::Tag::ColorSpace, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0));
    let interop = exif
        .get_field(exif::Tag::InteroperabilityIndex, exif::In::PRIMARY)
        .and_then(|f| match &f.value {
            exif::Value::Ascii(v) => v
                .first()
                .map(|s| String::from_utf8_lossy(s).trim().to_string()),
            _ => None,
        });
    match (space, interop.as_deref()) {
        (None | Some(1), _) => ExifColorSpace::Srgb,
        (Some(2), _) | (_, Some("R03")) => ExifColorSpace::AdobeRgb,
        (_, Some("R98")) => ExifColorSpace::Srgb,
        _ => ExifColorSpace::Unknown,
    }
}

/// The ICC profile of a classic (not Big) TIFF, read from its first IFD:
/// tag 34675, typed BYTE or UNDEFINED, inline or at an offset.
fn tiff_icc_profile(bytes: &[u8]) -> Option<Vec<u8>> {
    let little = match bytes.get(..4)? {
        [b'I', b'I', 42, 0] => true,
        [b'M', b'M', 0, 42] => false,
        _ => return None,
    };
    let u16_at = |at: usize| -> Option<u16> {
        let b: [u8; 2] = bytes.get(at..at + 2)?.try_into().ok()?;
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let u32_at = |at: usize| -> Option<u32> {
        let b: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
        Some(if little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    let ifd = u32_at(4)? as usize;
    let entries = u16_at(ifd)? as usize;
    for i in 0..entries {
        let entry = ifd + 2 + i * 12;
        if u16_at(entry)? != 34675 {
            continue;
        }
        if !matches!(u16_at(entry + 2)?, 1 | 7) {
            return None;
        }
        let count = u32_at(entry + 4)? as usize;
        let start = if count <= 4 {
            entry + 8
        } else {
            u32_at(entry + 8)? as usize
        };
        return bytes
            .get(start..start.checked_add(count)?)
            .map(<[u8]>::to_vec);
    }
    None
}

/// The EXIF orientation of the original file, for formats whose pixels are
/// decoded without it.
fn exif_orientation(bytes: &[u8]) -> Option<image::metadata::Orientation> {
    let exif = exif::Reader::new()
        .read_from_container(&mut Cursor::new(bytes))
        .ok()?;
    let value = exif
        .get_field(exif::Tag::Orientation, exif::In::PRIMARY)?
        .value
        .get_uint(0)?;
    image::metadata::Orientation::from_exif(value as u8)
}

pub(crate) fn convert_rgb_profile(
    input: &Rgba32FImage,
    profile: &ColorProfile,
) -> Result<Rgba32FImage> {
    // Match the ICC actually embedded in our exports. ICC colorants are fixed-
    // point; comparing a parsed profile against unquantized built-in colorants
    // introduces a small matrix mismatch, amplified by encoding near black.
    let mut destination = ColorProfile::new_from_slice(&ColorProfile::new_srgb().encode()?)?;
    destination.cicp = None;
    destination.red_trc = Some(ToneReprCurve::Parametric(vec![1.0]));
    destination.green_trc = destination.red_trc.clone();
    destination.blue_trc = destination.red_trc.clone();
    let transform = profile.create_transform_f32(
        Layout::Rgba,
        &destination,
        Layout::Rgba,
        TransformOptions {
            rendering_intent: RenderingIntent::RelativeColorimetric,
            prefer_fixed_point: false,
            allow_extended_range_rgb_xyz: true,
            ..Default::default()
        },
    )?;
    // One call over the whole image runs on one core; the transform is
    // per-pixel, so blocks of it can run on all of them.
    use rayon::prelude::*;
    let mut pixels = vec![0.0; input.as_raw().len()];
    const BLOCK: usize = 16384 * 4;
    pixels
        .par_chunks_mut(BLOCK)
        .zip(input.as_raw().par_chunks(BLOCK))
        .try_for_each(|(dst, src)| {
            transform.transform(src, dst)?;
            // Alpha is coverage, never a color coordinate.
            for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                d[3] = s[3];
            }
            anyhow::ensure!(
                dst.iter().all(|v| v.is_finite()),
                "ICC conversion produced non-finite pixels"
            );
            Ok::<(), anyhow::Error>(())
        })?;
    image::ImageBuffer::from_raw(input.width(), input.height(), pixels)
        .context("Invalid input dimensions")
}

#[cfg(test)]
mod tests {
    /// A 16-bit floating-point TIFF, as video and HDR tools export frames:
    /// a 2×1 RGB image, one half-grey pixel and one white.
    fn half_float_tiff() -> Vec<u8> {
        fn f16(v: f32) -> u16 {
            // Enough for exact values like 0.5 and 1.0.
            let bits = v.to_bits();
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            (((bits >> 16) & 0x8000) as u16)
                | ((exp as u16) << 10)
                | (((bits >> 13) & 0x3ff) as u16)
        }
        let pixels: Vec<u16> = [0.5f32, 0.5, 0.5, 1.0, 1.0, 1.0]
            .iter()
            .map(|&v| f16(v))
            .collect();
        let data: Vec<u8> = pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
        let tags: [(u16, u16, u32, u32); 11] = [
            (256, 3, 1, 2), // width
            (257, 3, 1, 1), // height
            (258, 3, 3, 0), // bits per sample -> offset patched below
            (259, 3, 1, 1), // no compression
            (262, 3, 1, 2), // RGB
            (273, 4, 1, 0), // strip offset -> patched
            (277, 3, 1, 3), // samples per pixel
            (278, 3, 1, 1), // rows per strip
            (279, 4, 1, data.len() as u32),
            (284, 3, 1, 1), // chunky
            (339, 3, 3, 0), // sample format -> offset patched (3 = float)
        ];
        let ifd_at = 8u32;
        let ifd_len = 2 + tags.len() as u32 * 12 + 4;
        let bits_at = ifd_at + ifd_len;
        let format_at = bits_at + 6;
        let data_at = format_at + 6;
        let mut out = b"II*\0".to_vec();
        out.extend_from_slice(&ifd_at.to_le_bytes());
        out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        for (tag, kind, count, value) in tags {
            let value = match tag {
                258 => bits_at,
                273 => data_at,
                339 => format_at,
                _ => value,
            };
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        for v in [16u16, 16, 16, 3, 3, 3] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&data);
        out
    }

    /// Whatever the library lists the editor must open, and alike.
    #[test]
    fn every_listed_image_format_opens() {
        use image::{DynamicImage, ImageFormat::*};
        let photo = DynamicImage::ImageRgb8(image::RgbImage::from_fn(16, 12, |x, y| {
            image::Rgb([(x * 15) as u8, (y * 20) as u8, 128])
        }));
        let open = |image: &DynamicImage, format| {
            let mut file = std::io::Cursor::new(Vec::new());
            image.write_to(&mut file, format).unwrap();
            decode_profiled_photo(&file.into_inner()).unwrap_or_else(|e| panic!("{format:?}: {e}"))
        };
        let want = open(&photo, Png).pixels;
        for format in [Bmp, Tiff, WebP, Tga, Ico, Qoi, Pnm, OpenExr, Hdr] {
            let image = match format {
                OpenExr | Hdr => {
                    let mut light = photo.to_rgb32f();
                    for v in light.iter_mut() {
                        *v = crate::color_engine::spaces::decode(*v as f64, super::Transfer::Srgb)
                            as f32;
                    }
                    DynamicImage::ImageRgb32F(light)
                }
                Ico => DynamicImage::ImageRgba8(photo.to_rgba8()),
                _ => photo.clone(),
            };
            let got = open(&image, format).pixels;
            let worst = got.iter().zip(want.iter()).map(|(a, b)| (a - b).abs());
            let worst = worst.fold(0f32, f32::max);
            assert!(worst < 0.01, "{format:?} is off by {worst}");
        }
        // Few colours, so only that it opens.
        assert_eq!(open(&photo, Gif).pixels.dimensions(), (16, 12));
        assert!(decode_profiled_photo(b"not a photograph at all").is_err());
    }

    #[test]
    fn half_float_tiffs_are_read() {
        let frame = decode_profiled_photo(&half_float_tiff()).expect("half-float TIFF decodes");
        assert_eq!(frame.pixels.dimensions(), (2, 1));
        let grey = frame.pixels.get_pixel(0, 0);
        let white = frame.pixels.get_pixel(1, 0);
        // sRGB 0.5 is about 0.214 linear; white stays white.
        assert!((grey[0] - 0.214).abs() < 0.01, "{grey:?}");
        assert!((white[1] - 1.0).abs() < 0.01, "{white:?}");
    }

    #[test]
    fn sparse_orientation_matches_full_frame_for_every_orientation() {
        use rawler::decoders::Orientation::*;
        let (width, height) = (337, 211);
        let original = image::Rgba32FImage::from_fn(width, height, |x, y| {
            image::Rgba([x as f32, y as f32, (y * width + x) as f32, 0.5])
        });
        let sparse = super::Unrecovered {
            pixels: original
                .pixels()
                .enumerate()
                .filter(|(i, _)| i % 17 == 0 || *i == 71106)
                .map(|(i, p)| (i as u32, [p[0], p[1], p[2]]))
                .collect(),
        };
        for orientation in [
            Normal,
            Unknown,
            HorizontalFlip,
            VerticalFlip,
            Rotate180,
            Rotate90,
            Rotate270,
            Transpose,
            Transverse,
        ] {
            let expected = crate::image_processing::apply_orientation(
                image::DynamicImage::ImageRgba32F(original.clone()),
                orientation,
            )
            .into_rgba32f();
            let mapped = sparse.clone().oriented(width, height, orientation);
            for ((index, rgb), (stored, _)) in mapped.pixels.into_iter().zip(&sparse.pixels) {
                let (ux, uy) = (index % expected.width(), index / expected.width());
                assert_eq!(&expected.get_pixel(ux, uy).0[..3], &rgb);
                // And where the EXIF definition of the orientation puts it.
                let (x, y) = (stored % width, stored / width);
                let exif = orientation.to_u16().max(1);
                assert_eq!(
                    (ux, uy),
                    crate::image_processing::exif_spec_position(exif, x, y, width, height),
                    "{orientation:?}"
                );
            }
        }
    }
    use super::*;
    use image::{ImageBuffer, ImageEncoder, Rgba};

    fn png_with_profile(profile: Option<Vec<u8>>) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
        if let Some(profile) = profile {
            encoder.set_icc_profile(profile).unwrap();
        }
        encoder
            .write_image(&[128, 64, 192, 100], 1, 1, image::ExtendedColorType::Rgba8)
            .unwrap();
        bytes
    }

    #[test]
    fn fallback_decodes_srgb_once_and_preserves_alpha() {
        let frame = decode_profiled_photo(&png_with_profile(None)).unwrap();
        let pixel = frame.pixels.get_pixel(0, 0);
        for (i, value) in [128.0, 64.0, 192.0].iter().enumerate() {
            let expected = super::super::spaces::decode(value / 255.0, Transfer::Srgb) as f32;
            assert!(
                (pixel[i] - expected).abs() < 2e-5,
                "{pixel:?} expected {expected}"
            );
        }
        assert_eq!(pixel[3], 100.0 / 255.0);
        assert_eq!(frame.color.reference, ReferenceDomain::Display);
        assert_eq!(frame.provenance.warnings.len(), 1);
    }

    #[test]
    fn tagged_p3_preserves_out_of_srgb_headroom() {
        let p3 = ColorProfile::new_display_p3();
        let input = ImageBuffer::from_pixel(1, 1, Rgba([1.0, 0.0, 0.0, 0.3]));
        let output = convert_rgb_profile(&input, &p3).unwrap();
        let p = output.get_pixel(0, 0);
        assert!(
            p[0] > 1.2 && p[1] < -0.03 && p[2] < -0.01,
            "P3 red clipped: {p:?}"
        );
        assert_eq!(p[3], 0.3);
        let frame = decode_profiled_photo(&png_with_profile(Some(p3.encode().unwrap()))).unwrap();
        assert!(frame.provenance.profile_hash.is_some());
        assert!(frame.provenance.warnings.is_empty());
    }

    #[test]
    fn corrupt_profile_and_ambiguous_gamma_fail_closed() {
        assert!(decode_profiled_photo(&png_with_profile(Some(vec![0; 128]))).is_err());
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, 1, 1);
            encoder.set_source_gamma(png::ScaledFloat::new(1.0));
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[128]).unwrap();
        }
        assert!(decode_profiled_photo(&bytes).is_err());
    }

    #[test]
    fn gray_profiles_are_not_applied_to_rgb_pixels() {
        let profile = ColorProfile::new_gray_with_gamma(2.2).encode().unwrap();
        assert!(decode_profiled_photo(&png_with_profile(Some(profile))).is_err());
    }

    #[test]
    fn jpeg_fallback_remains_display_referred() {
        let image =
            DynamicImage::ImageRgb8(ImageBuffer::from_pixel(8, 8, image::Rgb([128, 128, 128])));
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, ImageFormat::Jpeg).unwrap();
        let frame = decode_profiled_photo(bytes.get_ref()).unwrap();
        assert_eq!(frame.color.reference, ReferenceDomain::Display);
        assert_eq!(frame.color.transfer, Transfer::Linear);
        assert!((frame.pixels.get_pixel(0, 0)[0] - 0.216).abs() < 0.005);
    }

    #[test]
    fn embedded_orientation_is_applied_once() {
        let exif = b"II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
        encoder.set_exif_metadata(exif.to_vec()).unwrap();
        encoder
            .write_image(
                &[255, 0, 0, 255, 0, 0, 255, 128],
                2,
                1,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
        let frame = decode_profiled_photo(&bytes).unwrap();
        assert_eq!(frame.pixels.dimensions(), (1, 2));
        assert!(frame.pixels.get_pixel(0, 0)[0] > 0.99);
        assert_eq!(frame.pixels.get_pixel(0, 1)[3], 128.0 / 255.0);
    }

    /// A pure red PNG carrying EXIF ColorSpace "uncalibrated" and, when
    /// given, a DCF interoperability index, as cameras shooting Adobe RGB do.
    fn uncalibrated_red(interop: Option<&[u8; 4]>) -> Vec<u8> {
        let le16 = |v: u16| v.to_le_bytes();
        let le32 = |v: u32| v.to_le_bytes();
        let mut exif = b"II\x2a\0".to_vec();
        exif.extend(le32(8));
        // IFD0: a pointer to the Exif IFD at 26.
        exif.extend(le16(1));
        exif.extend([le16(0x8769), le16(4)].concat());
        exif.extend([le32(1), le32(26), le32(0)].concat());
        // Exif IFD: ColorSpace 65535, and the interoperability IFD at 56.
        let entries = if interop.is_some() { 2 } else { 1 };
        exif.extend(le16(entries));
        exif.extend([le16(0xA001), le16(3)].concat());
        exif.extend([le32(1), le32(0xFFFF)].concat());
        if let Some(index) = interop {
            exif.extend([le16(0xA005), le16(4)].concat());
            exif.extend([le32(1), le32(56)].concat());
            exif.extend(le32(0));
            exif.extend(le16(1));
            exif.extend([le16(0x0001), le16(2)].concat());
            exif.extend(le32(4));
            exif.extend(index);
        }
        exif.extend(le32(0));
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
        encoder.set_exif_metadata(exif).unwrap();
        encoder
            .write_image(&[255, 0, 0], 1, 1, image::ExtendedColorType::Rgb8)
            .unwrap();
        bytes
    }

    #[test]
    fn exif_adobe_rgb_is_read_as_adobe_rgb() {
        let frame = decode_profiled_photo(&uncalibrated_red(Some(b"R03\0"))).unwrap();
        let red = frame.pixels.get_pixel(0, 0).0;
        // Adobe RGB's red has sRGB's hue but more light (Y 0.297 against
        // 0.213), so read as Adobe RGB it is 1.4 in linear sRGB.
        assert!(
            (red[0] - 1.398).abs() < 0.01 && red[1].abs() < 1e-3,
            "{red:?}"
        );
        assert_eq!(frame.provenance.interpretation, "exif_adobe_rgb");
        assert!(frame.source_profile.is_some());
        // R98 is sRGB, and "uncalibrated" alone is read as sRGB, not refused.
        for bytes in [uncalibrated_red(Some(b"R98\0")), uncalibrated_red(None)] {
            let frame = decode_profiled_photo(&bytes).unwrap();
            let red = frame.pixels.get_pixel(0, 0).0;
            assert!(
                (red[0] - 1.0).abs() < 1e-3 && red[1].abs() < 1e-3,
                "{red:?}"
            );
        }
    }

    #[test]
    fn tagged_and_assumed_srgb_match() {
        let untagged = decode_profiled_photo(&png_with_profile(None)).unwrap();
        let tagged = decode_profiled_photo(&png_with_profile(Some(
            ColorProfile::new_srgb().encode().unwrap(),
        )))
        .unwrap();
        assert_eq!(untagged.pixels, tagged.pixels);
    }

    /// Real files of every system-decoded format, converted from a Display
    /// P3 JPEG, when the scratch fixtures exist on this machine.
    #[test]
    #[cfg(target_os = "macos")]
    fn system_codec_formats_keep_their_profile() {
        let dir = std::env::temp_dir().join("darkroom_index_codec_fixture");
        let _ = std::fs::create_dir_all(&dir);
        // A small wide-gamut source: saturated P3 red, which sRGB cannot hold.
        let source = dir.join("p3.png");
        image::RgbImage::from_pixel(16, 8, image::Rgb([255, 0, 0]))
            .save(&source)
            .unwrap();
        let tagged = dir.join("p3-tagged.png");
        let profile = "/System/Library/ColorSync/Profiles/Display P3.icc";
        if !std::path::Path::new(profile).exists() {
            return;
        }
        let ok = std::process::Command::new("sips")
            .args(["--embedProfile", profile])
            .arg(&source)
            .arg("--out")
            .arg(&tagged)
            .output()
            .is_ok_and(|o| o.status.success());
        if !ok {
            return;
        }
        let reference = decode_profiled_photo(&std::fs::read(&tagged).unwrap()).unwrap();
        let red = reference.pixels.get_pixel(0, 0).0;
        assert!(
            red[0] > 1.0 || red[1] < 0.0,
            "P3 red should fall outside sRGB: {red:?}"
        );
        for format in ["heic", "avif", "psd", "tiff"] {
            let out = dir.join(format!("p3.{format}"));
            let converted = std::process::Command::new("sips")
                .args(["-s", "format", format])
                .arg(&tagged)
                .arg("--out")
                .arg(&out)
                .output()
                .is_ok_and(|o| o.status.success());
            if !converted {
                continue;
            }
            let frame = decode_profiled_photo(&std::fs::read(&out).unwrap())
                .unwrap_or_else(|e| panic!("{format}: {e}"));
            let got = frame.pixels.get_pixel(0, 0).0;
            // Lossy formats move the value a little; the profile must not be
            // lost, which would move it a lot.
            for c in 0..3 {
                assert!(
                    (got[c] - red[c]).abs() < 0.06,
                    "{format} lost its colour profile: {got:?} vs {red:?}"
                );
            }
            assert_eq!(frame.pixels.dimensions(), (16, 8), "{format} changed size");
        }
    }

    /// A rotated HEIC, made by macOS from a JPEG tagged Orientation 6, turns
    /// upright once — not twice through the copy of the tag `sips` leaves
    /// in its PNG. Skipped where `sips` is unavailable.
    #[test]
    #[cfg(target_os = "macos")]
    fn rotated_heic_is_turned_upright_once() {
        let dir = std::env::temp_dir().join("darkroom_index_heic_orientation");
        let _ = std::fs::create_dir_all(&dir);
        // Stored 64×32: the left half red, the right half blue. Orientation
        // 6 puts the stored left edge along the top.
        let stored = image::RgbImage::from_fn(64, 32, |x, _| {
            if x < 32 {
                image::Rgb([255, 0, 0])
            } else {
                image::Rgb([0, 0, 255])
            }
        });
        let exif = b"II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
        let mut jpeg = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95);
        encoder.set_exif_metadata(exif.to_vec()).unwrap();
        encoder
            .write_image(stored.as_raw(), 64, 32, image::ExtendedColorType::Rgb8)
            .unwrap();
        let source = dir.join("rot6.jpg");
        let heic = dir.join("rot6.heic");
        std::fs::write(&source, &jpeg).unwrap();
        let converted = std::process::Command::new("sips")
            .args(["-s", "format", "heic"])
            .arg(&source)
            .arg("--out")
            .arg(&heic)
            .output()
            .is_ok_and(|o| o.status.success());
        if !converted {
            return;
        }
        let bytes = std::fs::read(&heic).unwrap();
        // Only meaningful if the HEIC kept its orientation and stored pixels.
        if exif_orientation(&bytes) != Some(image::metadata::Orientation::Rotate90) {
            return;
        }
        let frame = decode_profiled_photo(&bytes).unwrap();
        let legacy = crate::image_loader::load_image_with_orientation(&bytes, None)
            .unwrap()
            .into_rgb32f();
        let v3 = DynamicImage::ImageRgba32F(frame.pixels).into_rgb32f();
        for (name, image) in [("v3", v3), ("legacy", legacy)] {
            assert_eq!(image.dimensions(), (32, 64), "{name}: wrong orientation");
            let top = image.get_pixel(16, 8).0;
            let bottom = image.get_pixel(16, 56).0;
            assert!(top[0] > top[2], "{name}: red should be at the top: {top:?}");
            assert!(
                bottom[2] > bottom[0],
                "{name}: blue at the bottom: {bottom:?}"
            );
        }
    }

    /// Decode cost on a real 33-megapixel JPEG, when it is on this machine.
    /// `cargo test --release --lib decode_cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn decode_cost() {
        let path = std::path::Path::new(&std::env::var("HOME").unwrap())
            .join("Desktop/Test Photos/NYC/DSC08270.JPG");
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let start = std::time::Instant::now();
        let frame = decode_profiled_photo(&bytes).unwrap();
        println!(
            "decode + profile, {}x{}: {:.0} ms",
            frame.pixels.width(),
            frame.pixels.height(),
            start.elapsed().as_secs_f64() * 1000.0
        );
    }
}
