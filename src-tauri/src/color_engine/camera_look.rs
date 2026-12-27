//! The creative look a Sony camera was set to, and the colours its FL look
//! gives (docs/raw-look.md).
//!
//! Adobe's profiles show a RAW as the camera's Standard look does, whatever
//! look it was shot in. In FL, a film look, violet light is blue, purple haze
//! is quieter and skin under magenta light stays warm. Someone who shot in FL
//! chose that on the camera's screen, so Adobe Color takes it over.

/// FL among the camera's looks, as its maker note numbers them.
pub const FL: u32 = 18;

/// The look a Sony RAW was shot in: the maker note's ColorMode. `None` for
/// any other file.
pub fn sony_look(raw: &[u8]) -> Option<u32> {
    if raw.get(..4)? != b"II*\0" {
        return None;
    }
    let make = entry(raw, long(raw, 4)?, 0x010f)?;
    let make_at = long(raw, make + 8)? as usize;
    if !raw.get(make_at..make_at + 4)?.eq_ignore_ascii_case(b"SONY") {
        return None;
    }
    let exif = long(raw, entry(raw, long(raw, 4)?, 0x8769)? + 8)?;
    let note = long(raw, entry(raw, exif, 0x927c)? + 8)?;
    let named = raw.get(note as usize..note as usize + 4)? == b"SONY";
    long(
        raw,
        entry(raw, note + if named { 12 } else { 0 }, 0xb029)? + 8,
    )
}

fn long(raw: &[u8], at: usize) -> Option<u32> {
    let bytes = raw.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

/// Where the entry for `tag` starts in the TIFF directory at `directory`.
fn entry(raw: &[u8], directory: u32, tag: u16) -> Option<usize> {
    let start = directory as usize;
    let short = |at: usize| Some(u16::from_le_bytes([*raw.get(at)?, *raw.get(at + 1)?]));
    (0..short(start)? as usize)
        .map(|i| start + 2 + 12 * i)
        .find(|&at| short(at) == Some(tag))
}

// ---- FL's colours ----

// Fitted to the camera's own pictures of 31 photos from two concerts and a
// portrait session, beside the same RAWs through Adobe Color. By Oklab
// chroma (rows) and hue (columns, every 10 degrees from `FIRST_HUE`);
// nothing at either end, so greens, skies and daylight skin stay Adobe's.
const FIRST_HUE: f32 = 250.0;
const HUE_STEP: f32 = 10.0;
const CHROMAS: [f32; 5] = [0.02, 0.06, 0.10, 0.16, 0.24];
/// Degrees the hue turns by.
#[rustfmt::skip]
const TURN: [[f32; 16]; 5] = [
    [0.0, -9.3, -14.9, -20.8, -24.7, -22.9, -15.5, -5.8, 3.3, 10.4, 15.1, 16.8, 15.8, 11.4, 5.4, 0.0],
    [0.0, -9.0, -13.8, -20.2, -24.9, -23.0, -15.2, -5.4, 3.6, 10.5, 15.1, 16.5, 15.1, 10.6, 4.9, 0.0],
    [0.0, -5.8, -9.2, -17.4, -24.1, -21.8, -12.5, -3.1, 4.7, 10.9, 15.0, 16.2, 14.4, 9.4, 3.7, 0.0],
    [0.0, -3.8, -5.9, -15.1, -21.0, -17.0, -7.5, 0.2, 5.7, 10.9, 14.7, 15.9, 13.8, 8.5, 2.9, 0.0],
    [0.0, -1.5, -4.5, -13.8, -18.4, -13.8, -4.5, 2.5, 6.2, 10.7, 14.4, 15.5, 13.4, 8.3, 3.1, 0.0],
];
/// How much of its chroma a colour keeps. The strongest keep more than the
/// camera leaves them: it also shows them brighter, and dimmer they looked
/// dull.
#[rustfmt::skip]
const KEEP: [[f32; 16]; 5] = [
    [1.00, 0.79, 0.73, 0.76, 0.78, 0.75, 0.68, 0.64, 0.63, 0.63, 0.65, 0.66, 0.66, 0.71, 0.83, 1.00],
    [1.00, 0.80, 0.73, 0.77, 0.81, 0.76, 0.68, 0.64, 0.63, 0.64, 0.66, 0.68, 0.70, 0.75, 0.86, 1.00],
    [1.00, 0.97, 0.87, 0.89, 0.93, 0.86, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.82, 0.94, 1.00, 1.00],
    [1.00, 1.00, 1.00, 0.98, 1.00, 0.98, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.89, 1.00, 1.00, 1.00],
    [1.00, 1.00, 1.00, 0.99, 1.00, 0.98, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 1.00, 1.00, 1.00],
];

/// A linear sRGB colour of the finished picture as FL has it.
pub fn film(c: [f32; 3]) -> [f32; 3] {
    let cone = |r: f32, g: f32, b: f32| (r * c[0] + g * c[1] + b * c[2]).cbrt();
    let l = cone(0.412_221_46, 0.536_332_55, 0.051_445_995);
    let m = cone(0.211_903_5, 0.680_699_5, 0.107_396_96);
    let s = cone(0.088_302_46, 0.281_718_85, 0.629_978_7);
    let light = 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s;
    let a = 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s;
    let b = 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s;
    let chroma = a.hypot(b);
    if chroma < 1e-5 {
        return c;
    }
    let hue = (b.atan2(a).to_degrees() - FIRST_HUE).rem_euclid(360.0) / HUE_STEP;
    let column = hue as usize;
    if column + 1 >= TURN[0].len() {
        return c;
    }
    let across = hue - column as f32;
    let strength = chroma.clamp(CHROMAS[0], CHROMAS[4]);
    let row = (1..4).rev().find(|&i| strength >= CHROMAS[i]).unwrap_or(0);
    let down = (strength - CHROMAS[row]) / (CHROMAS[row + 1] - CHROMAS[row]);
    let read = |table: &[[f32; 16]; 5]| {
        let along = |r: usize| table[r][column] * (1.0 - across) + table[r][column + 1] * across;
        along(row) * (1.0 - down) + along(row + 1) * down
    };
    let (sin, cos) = read(&TURN).to_radians().sin_cos();
    let keep = read(&KEEP);
    let (a, b) = (keep * (a * cos - b * sin), keep * (a * sin + b * cos));
    let l = (light + 0.396_337_78 * a + 0.215_803_76 * b).powi(3);
    let m = (light - 0.105_561_346 * a - 0.063_854_17 * b).powi(3);
    let s = (light - 0.089_484_18 * a - 1.291_485_5 * b).powi(3);
    [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
        -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A little-endian TIFF with just the tags read here.
    fn arw(make: &[u8; 8], look: u32) -> Vec<u8> {
        let mut raw = b"II*\0\x08\0\0\0".to_vec();
        let mut directory = |entries: &[(u16, u32)]| {
            raw.extend((entries.len() as u16).to_le_bytes());
            for (tag, value) in entries {
                raw.extend(tag.to_le_bytes());
                raw.extend(4u16.to_le_bytes());
                raw.extend(1u32.to_le_bytes());
                raw.extend(value.to_le_bytes());
            }
        };
        directory(&[(0x010f, 62), (0x8769, 34)]); // at 8, 26 long
        directory(&[(0x927c, 48)]); // at 34, 14 long
        directory(&[(0xb029, look)]); // at 48, 14 long
        raw.extend(make);
        raw
    }

    #[test]
    fn the_look_is_read_from_sonys_files_only() {
        let fl = arw(b"SONY\0\0\0\0", FL);
        assert_eq!(sony_look(&fl), Some(FL));
        assert_eq!(sony_look(&arw(b"SONY\0\0\0\0", 0)), Some(0));
        assert_eq!(sony_look(&arw(b"NIKON\0\0\0", FL)), None);
        for cut in 0..fl.len() {
            let _ = sony_look(&fl[..cut]); // damaged files don't panic
        }
        assert_eq!(sony_look(b"II*\0\xff\xff\xff\xff"), None);
    }

    #[test]
    fn violet_goes_blue_and_the_rest_stays() {
        // The haze of a violet stage light: red led green well, now barely.
        let [r, g, b] = film([0.10, 0.02, 0.30]);
        assert!(b > 0.2 && r < 0.06 && g > 0.02, "{r} {g} {b}");
        // Grey, daylight skin, foliage, sky.
        for c in [
            [0.3, 0.3, 0.3],
            [0.55, 0.32, 0.20],
            [0.10, 0.20, 0.05],
            [0.20, 0.40, 0.70],
        ] {
            let f = film(c);
            for k in 0..3 {
                assert!((f[k] - c[k]).abs() < 1e-3, "{c:?} {f:?}");
            }
        }
    }

    #[test]
    fn neighbouring_colours_stay_neighbours() {
        // Round the hues at several strengths: no step anywhere.
        for strength in [0.1, 0.4, 0.8] {
            let at = |i: usize| {
                let t = i as f32 / 3600.0 * std::f32::consts::TAU;
                film([0.0, 2.094, 4.189].map(|p| 0.3 * (1.0 + strength * (t + p).cos())))
            };
            for i in 0..3600 {
                let (a, b) = (at(i), at(i + 1));
                for k in 0..3 {
                    assert!((a[k] - b[k]).abs() < 0.004, "{i}: {a:?} {b:?}");
                }
            }
        }
    }
}
