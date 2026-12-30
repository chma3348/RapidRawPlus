//! The colour mixer, as Lightroom's Color Mixer works.
//!
//! Worked out from Lightroom's exports of the chart with each of the eight
//! colours' Hue, Saturation and Luminance at -100 and +100 (October 2026;
//! docs/colour-sliders-calibration.md). All 51 come out of one small model:
//!
//! - it works on hue, saturation and value of light in ProPhoto's primaries;
//! - each hue is shared between the two bands either side of it, by a raised
//!   cosine: a band acts in full at its centre and not at all at the next;
//! - Hue turns the hue by a set number of degrees per band and direction;
//! - Saturation down goes to the middle of the brightest and darkest channel,
//!   and up brings the darkest channel down, less in the dark;
//! - Luminance scales the light by how colourful it already is, less in the
//!   dark, so greys stay put and skin moves far less than a red flower. Bright
//!   colours keep their amount of colour as they darken, so they turn richer;
//! - and that light is not quite what the screen shows: it opens up toward
//!   white, so a pale sky holds more colour than its numbers say.
//!
//! Two things are ours. Darkening eases off in pale tones, where Lightroom's
//! breaks a pale pink cloud into dark patches; and a colour brightened past
//! white fades to it evenly.
//!
//! The shader does the work (`mixer_as_lightroom`); this holds the numbers.

/// Degrees a band turns by at -100 and at +100.
const TURNS: [[f32; 2]; 8] = [
    [29.3, 29.8],
    [30.2, 27.9],
    [32.0, 40.5],
    [39.7, 53.5],
    [55.7, 67.1],
    [59.1, 36.7],
    [39.2, 52.7],
    [50.0, 30.8],
];
/// How strong each band is against the others: darkening, lightening, and
/// raising saturation.
const DARKENS: [f32; 8] = [1.091, 1.017, 1.034, 1.023, 0.999, 0.890, 0.997, 0.985];
const LIGHTENS: [f32; 8] = [1.110, 0.940, 0.964, 0.955, 1.070, 0.902, 0.986, 1.072];
const SATURATES: [f32; 8] = [1.054, 1.059, 0.994, 1.031, 0.932, 1.000, 0.974, 0.913];

/// What the shader multiplies in: hue in degrees, saturation -1..1 and more,
/// luminance likewise, and 1 to say the mixer works this way.
pub fn parameters(bands: &[[f32; 3]; 8]) -> [[f32; 4]; 8] {
    std::array::from_fn(|i| {
        let [hue, saturation, luminance] = bands[i].map(|v| v / 100.);
        [
            hue * TURNS[i][usize::from(hue > 0.)],
            saturation * if saturation > 0. { SATURATES[i] } else { 1. },
            luminance
                * if luminance < 0. {
                    DARKENS[i]
                } else {
                    LIGHTENS[i]
                },
            1.,
        ]
    })
}

/// How the light Lightroom's mixer sees opens up toward white. The shader
/// has these too (`mixer_light_for`, `mixer_shown_for`).
const OPENS: [f64; 3] = [0.320, -0.490, 0.523];

/// The light Lightroom's mixer sees for a tone shown on screen (linear,
/// 0..1).
fn light_for(shown: f64) -> f64 {
    shown * (shown * (OPENS[0] + shown * (OPENS[1] + shown * OPENS[2]))).exp()
}

/// That light at each of `tones`: how bright the rendering shows a grey
/// (display-encoded) at even steps of its DaVinci Intermediate value.
/// Strictly rising, past the last tone that differs from white too, so the
/// shader can go back.
pub fn light(tones: &[f32]) -> Vec<f32> {
    let mut last = -1e-7;
    tones
        .iter()
        .enumerate()
        .map(|(i, &tone)| {
            let t = f64::from(tone);
            let shown = if t <= 0.04045 {
                t / 12.92
            } else {
                ((t + 0.055) / 1.055).powf(2.4)
            };
            // Tones the rendering crushes to black still differ in light.
            let least = last + 1e-7 * (i as f64 + 1.);
            last = light_for(shown).max(least);
            last as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::OPENS;

    #[test]
    fn the_shader_sees_the_same_light() {
        let shader = include_str!("../shaders/color_v3/primary.wgsl");
        let [a, b, c] = OPENS;
        for (x, times) in [("shown", 1), ("x", 1)] {
            let curve = format!("({x} * ({x} * {c:.3} + {b:.3}) + {a:.3})");
            assert_eq!(shader.matches(&curve).count(), times, "{curve}");
        }
    }
}
