//! EXIF put into the formats the metadata library cannot write: TIFF, whose
//! picture it would rewrite, WebP, where it does nothing and says nothing, JPEG
//! XL, which has to be boxed first, and PNG, where it writes an old text form
//! that not every reader knows (this app's among them).
//! `exif` is a little-endian EXIF block, as a JPEG's APP1 segment holds it.
//! The picture's own bytes are never touched.

const SHORT: u16 = 3;
const LONG: u16 = 4;
/// The tags holding the offset of a further directory: EXIF, GPS, and
/// Interoperability within EXIF.
const POINTERS: [u16; 3] = [0x8769, 0x8825, 0xA005];

type Entry = [u8; 12];

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn tag(e: &Entry) -> u16 {
    u16::from_le_bytes([e[0], e[1]])
}

/// The directory at `at`: where its entries start, and the entries.
fn directory(b: &[u8], at: usize) -> Option<(usize, Vec<Entry>)> {
    let count = u16_at(b, at)? as usize;
    let entries = b.get(at + 2..at + 2 + count * 12)?;
    let entries = entries.chunks_exact(12).map(|e| e.try_into().unwrap());
    Some((at + 2, entries.collect()))
}

/// How many bytes the entry's value takes; over four it lies elsewhere, and
/// the entry holds its offset.
fn size(e: &Entry) -> Option<usize> {
    let each: usize = match u16::from_le_bytes([e[2], e[3]]) {
        1 | 2 | 6 | 7 => 1,
        SHORT | 8 => 2,
        LONG | 9 | 11 | 13 => 4,
        5 | 10 | 12 => 8,
        _ => return None,
    };
    each.checked_mul(u32::from_le_bytes([e[4], e[5], e[6], e[7]]) as usize)
}

/// The directory's offsets moved on by `by`, and those of the directories
/// it leads to.
fn relocate(b: &mut [u8], at: usize, by: u32, depth: u8) -> Option<()> {
    let (start, entries) = directory(b, at)?;
    for (i, e) in entries.iter().enumerate() {
        let further = POINTERS.contains(&tag(e));
        if !further && size(e)? <= 4 {
            continue;
        }
        let place = start + i * 12 + 8;
        let offset = u32_at(b, place)?;
        if further {
            relocate(b, offset as usize, by, depth.checked_sub(1)?)?;
        }
        b[place..place + 4].copy_from_slice(&offset.checked_add(by)?.to_le_bytes());
    }
    Some(())
}

/// The EXIF joined to a little-endian TIFF: its block appended, and the
/// picture's directory written again after it with the EXIF's entries among
/// its own, which win. `None`, and the file as it was, if either is not as
/// expected.
pub fn into_tiff(tiff: &mut Vec<u8>, exif: &[u8]) -> Option<()> {
    if tiff.get(..4)? != b"II*\0" || exif.get(..4)? != b"II*\0" {
        return None;
    }
    let (start, mut entries) = directory(tiff, u32_at(tiff, 4)? as usize)?;
    let next = u32_at(tiff, start + entries.len() * 12)?;
    let base = tiff.len().next_multiple_of(2);
    let mut block = exif.to_vec();
    let first = u32_at(&block, 4)? as usize;
    relocate(&mut block, first, u32::try_from(base).ok()?, 3)?;
    for e in directory(&block, first)?.1 {
        if entries.iter().all(|own| tag(own) != tag(&e)) {
            entries.push(e);
        }
    }
    entries.sort_by_key(tag);
    let at = (base + block.len()).next_multiple_of(2);
    let pointer = u32::try_from(at).ok()?;
    tiff.resize(base, 0);
    tiff.extend(block);
    tiff.resize(at, 0);
    tiff.extend((entries.len() as u16).to_le_bytes());
    tiff.extend(entries.iter().flatten());
    tiff.extend(next.to_le_bytes());
    tiff[4..8].copy_from_slice(&pointer.to_le_bytes());
    Some(())
}

/// The EXIF joined to a bare JPEG XL codestream: both in the format's own
/// container. `None`, and the file as it was, for anything else.
pub fn into_jxl(jxl: &mut Vec<u8>, exif: &[u8]) -> Option<()> {
    if jxl.get(..2)? != [0xFF, 0x0A] {
        return None;
    }
    let boxed = |kind: &[u8; 4], parts: &[&[u8]]| -> Option<Vec<u8>> {
        let length = 8 + parts.iter().map(|p| p.len()).sum::<usize>();
        let mut out = u32::try_from(length).ok()?.to_be_bytes().to_vec();
        out.extend(kind);
        parts.iter().for_each(|p| out.extend(*p));
        Some(out)
    };
    let mut out = boxed(b"JXL ", &[&[0x0D, 0x0A, 0x87, 0x0A]])?;
    out.extend(boxed(b"ftyp", &[b"jxl ", &[0; 4], b"jxl "])?);
    // The EXIF starts right after the four bytes that say where it does.
    out.extend(boxed(b"Exif", &[&[0; 4], exif])?);
    out.extend(boxed(b"jxlc", &[jxl])?);
    *jxl = out;
    Some(())
}

/// The EXIF joined to a WebP: its chunk after the picture's, and, for the
/// simple form of the file, the header that lets one follow. `None`, and the
/// file as it was, if it is not as expected.
pub fn into_webp(webp: &mut Vec<u8>, exif: &[u8]) -> Option<()> {
    const HAS_EXIF: u8 = 0x08;
    const HAS_ALPHA: u8 = 0x10;
    if webp.get(..4)? != b"RIFF" || webp.get(8..12)? != b"WEBP" {
        return None;
    }
    let data = webp.get(20..)?;
    let header = match webp.get(12..16)? {
        b"VP8X" => None,
        b"VP8 " => {
            if data.get(3..6)? != [0x9D, 0x01, 0x2A] {
                return None;
            }
            let side = |at| Some(u32::from(u16_at(data, at)? & 0x3FFF) - 1);
            Some((0, side(6)?, side(8)?))
        }
        b"VP8L" => {
            let bits = u32_at(data, 1)?;
            let alpha = if bits >> 28 & 1 == 1 { HAS_ALPHA } else { 0 };
            Some((alpha, bits & 0x3FFF, bits >> 14 & 0x3FFF))
        }
        _ => return None,
    };
    let mut out = webp.clone();
    if let Some((flags, width, height)) = header {
        let mut chunk = b"VP8X\x0A\0\0\0".to_vec();
        chunk.extend([flags, 0, 0, 0]);
        chunk.extend(&width.to_le_bytes()[..3]);
        chunk.extend(&height.to_le_bytes()[..3]);
        out.splice(12..12, chunk);
    }
    *out.get_mut(20)? |= HAS_EXIF;
    out.extend(b"EXIF");
    out.extend(u32::try_from(exif.len()).ok()?.to_le_bytes());
    out.extend(exif);
    out.resize(out.len().next_multiple_of(2), 0);
    let length = u32::try_from(out.len() - 8).ok()?;
    out[4..8].copy_from_slice(&length.to_le_bytes());
    *webp = out;
    Some(())
}

/// Whether an XMP packet says where the photo was taken.
fn names_a_place(xmp: &[u8]) -> bool {
    xmp.windows(6).any(|w| w == b"GPSLat" || w == b"GPSLon")
}

fn crc32(parts: &[&[u8]]) -> u32 {
    !parts.iter().copied().flatten().fold(!0u32, |crc, byte| {
        (0..8).fold(crc ^ u32::from(*byte), |c, _| {
            (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())
        })
    })
}

/// The EXIF in a PNG's own chunk, in place of any it had: one macOS wrote
/// holds the location, and so may its XMP, which then goes too. `None`, and
/// the file as it was, if it is not as expected.
pub fn into_png(png: &mut Vec<u8>, exif: &[u8]) -> Option<()> {
    const FIRST: usize = 8;
    if png.get(..FIRST)? != b"\x89PNG\r\n\x1a\n" || png.get(12..16)? != b"IHDR" {
        return None;
    }
    let mut out = png[..FIRST].to_vec();
    out.reserve(png.len() + exif.len() + 12);
    let mut at = FIRST;
    while at < png.len() {
        let length = u32::from_be_bytes(png.get(at..at + 4)?.try_into().ok()?) as usize;
        let end = at.checked_add(12)?.checked_add(length)?;
        let chunk = png.get(at..end)?;
        let (kind, data) = (&chunk[4..8], &chunk[8..8 + length]);
        let stale = match kind {
            b"eXIf" => true,
            b"tEXt" | b"zTXt" | b"iTXt" => {
                data.starts_with(b"Raw profile type ")
                    || data.starts_with(b"XML:com.adobe.xmp\0")
                        && (names_a_place(data) || data.get(18) == Some(&1))
            }
            _ => false,
        };
        if !stale {
            out.extend(chunk);
        }
        if kind == b"IHDR" {
            out.extend(u32::try_from(exif.len()).ok()?.to_be_bytes());
            out.extend(b"eXIf");
            out.extend(exif);
            out.extend(crc32(&[b"eXIf", exif]).to_be_bytes());
        }
        at = end;
    }
    *png = out;
    Some(())
}

/// A JPEG without the XMP that says where it was taken, if it has one: the
/// library replaces only the EXIF.
pub fn drop_xmp_place(jpeg: &mut Vec<u8>) {
    let mut at = 2;
    while jpeg.get(at) == Some(&0xFF) && jpeg.get(at + 1).is_some_and(|m| *m != 0xDA) {
        let Some(size) = jpeg.get(at + 2..at + 4) else {
            return;
        };
        let end = at + 2 + usize::from(u16::from_be_bytes([size[0], size[1]]));
        let Some(segment) = jpeg.get(at + 4..end) else {
            return;
        };
        if jpeg[at + 1] == 0xE1 && !segment.starts_with(b"Exif\0") && names_a_place(segment) {
            jpeg.drain(at..end);
        } else {
            at = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::color_engine::config::OutputSpace;
    use image::{DynamicImage, Rgba, RgbaImage};
    use std::io::{Cursor, Write};

    /// A photo with a camera, a place and a date to its name, on disk.
    fn photo(dir: &std::path::Path) -> std::path::PathBuf {
        use little_exif::{exif_tag::ExifTag, filetype::FileExtension, rational::uR64};
        let mut bytes = Vec::new();
        DynamicImage::new_rgb8(16, 12)
            .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Jpeg)
            .unwrap();
        let whole = |v| uR64 {
            nominator: v,
            denominator: 1,
        };
        let mut exif = little_exif::metadata::Metadata::new();
        exif.set_tag(ExifTag::Make("SONY".into()));
        exif.set_tag(ExifTag::Model("ILCE-7CM2".into()));
        exif.set_tag(ExifTag::LensModel("A lens with a long name".into()));
        exif.set_tag(ExifTag::DateTimeOriginal("2026:12:06 01:39:26".into()));
        exif.set_tag(ExifTag::ISO(vec![12800]));
        exif.set_tag(ExifTag::GPSLatitude(vec![whole(40), whole(1), whole(2)]));
        exif.set_tag(ExifTag::GPSLatitudeRef("N".into()));
        exif.write_to_vec(&mut bytes, FileExtension::JPEG).unwrap();
        let path = dir.join("photo.jpg");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// The EXIF in an encoded image, wherever its format keeps it.
    fn exif_in(bytes: &[u8]) -> exif::Exif {
        let reader = exif::Reader::new();
        if bytes[4..8] == *b"JXL " {
            let at = bytes.windows(4).position(|w| w == b"Exif").unwrap();
            let end = bytes.windows(4).position(|w| w == b"jxlc").unwrap() - 4;
            return reader.read_raw(bytes[at + 8..end].to_vec()).unwrap();
        }
        reader.read_from_container(&mut Cursor::new(bytes)).unwrap()
    }

    #[test]
    fn every_export_format_keeps_the_photos_details_and_its_picture() {
        use exif::{In, Tag};
        let dir = tempfile::tempdir().unwrap();
        let source = photo(dir.path());
        // An odd size, and see-through in places: each changes the container.
        let picture = |alpha: u8| {
            DynamicImage::ImageRgba8(RgbaImage::from_fn(33, 21, |x, y| {
                Rgba([
                    (x * 7) as u8,
                    (y * 11) as u8,
                    90,
                    if x < 9 { alpha } else { 255 },
                ])
            }))
        };
        jxl_oxide::integration::register_image_decoding_hook();
        // What a photo's edit file says of it: nothing yet, and an empty list.
        for sidecar in [
            None,
            Some(r#"{"version":1,"rating":0,"adjustments":null,"exif":{}}"#),
        ] {
            if let Some(text) = sidecar {
                let mut file = std::fs::File::create(dir.path().join("photo.jpg.dri")).unwrap();
                file.write_all(text.as_bytes()).unwrap();
            }
            for format in ["jpg", "png", "tif", "tiff", "webp", "avif", "jxl"] {
                for (alpha, strip) in [(255, false), (60, true)] {
                    let space = OutputSpace::Srgb;
                    let plain = crate::export_processing::encode_image_to_bytes(
                        &picture(alpha),
                        format,
                        90,
                        space,
                    )
                    .unwrap();
                    let mut bytes = plain.clone();
                    crate::exif_processing::write_image_with_metadata(
                        &mut bytes,
                        &source.to_string_lossy(),
                        format,
                        true,
                        strip,
                        space,
                    )
                    .unwrap();
                    let found = exif_in(&bytes);
                    let says = |tag, what: &str| {
                        let field = found.get_field(tag, In::PRIMARY);
                        let text = field.map(|f| f.display_value().to_string());
                        let text = text.unwrap_or_default();
                        assert!(text.contains(what), "{format}: {tag} is {text:?}");
                    };
                    says(Tag::Make, "SONY");
                    says(Tag::Model, "ILCE-7CM2");
                    says(Tag::LensModel, "A lens with a long name");
                    says(Tag::DateTimeOriginal, "2026-12-06 01:39:26");
                    says(Tag::PhotographicSensitivity, "12800");
                    let place = found.get_field(Tag::GPSLatitude, In::PRIMARY);
                    assert_eq!(place.is_none(), strip, "{format}: the place");
                    // AVIF is only written here, not read.
                    if format != "avif" {
                        let (a, b) = (
                            image::load_from_memory(&plain),
                            image::load_from_memory(&bytes),
                        );
                        assert!(a.unwrap() == b.unwrap(), "{format}: the picture changed");
                    }
                }
            }
        }
    }

    #[test]
    fn a_file_that_is_not_as_expected_is_left_alone() {
        for junk in [
            &b""[..],
            b"II*\0",
            b"RIFF\0\0\0\0WEBPVP8 ",
            b"\xFF\x0A",
            b"II*\0\xFF\xFF\xFF\xFF",
        ] {
            let mut bytes = junk.to_vec();
            assert!(super::into_tiff(&mut bytes, b"II*\0\x08\0\0\0").is_none());
            assert!(super::into_webp(&mut bytes, b"II*\0").is_none());
            assert!(super::into_png(&mut bytes, b"II*\0").is_none());
            super::drop_xmp_place(&mut bytes);
            assert_eq!(bytes, junk);
        }
    }
}
