//! What the light of a photograph is where it looks a certain way.
//!
//! A sky plate is an ordinary picture: what it should look like is what it
//! looks like. So a sky is laid on the photograph *as it is seen*, and kept
//! that way in its patch. But the photograph under it is in light of its
//! own: a RAW's scene light, which a camera profile and a tone curve turn
//! into a picture later on, or a JPEG's, turned back into a scene by an
//! installed input transform. `Medium` says which light a colour on screen
//! stands for, so that a change of light can be made in it, as the engine
//! makes it; and a RAW's patch carries the same thing (`Look`), so that the
//! engine can put the sky into that light.
//!
//! For a RAW nothing here models the rendering: a chart of colours is put
//! into the photo and rendered by the engine itself, and read back
//! (`chart`, `RawLight::read`). So a sky looks in the photo as it does in
//! the library, whatever profile the photo is developed through. Keeping it
//! as seen matters too: a profile spends most of a RAW's range on its
//! highlights, and eight bits of *light* left a dark sky in bands.

use image::{DynamicImage, ImageBuffer, Rgb, RgbImage};
use rayon::prelude::*;
use std::sync::Arc;

pub type Rgb3 = [f32; 3];

/// The curve patches of float sources are stored through.
const STORED_GAMMA: f32 = crate::ai_processing::LAMA_GAMMA;

pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

pub fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// The light a photograph's colours (as seen, sRGB, 0…1) stand for.
pub trait Medium: Send + Sync {
    /// Linear, sRGB primaries.
    fn light(&self, shown: Rgb3) -> Rgb3;
    /// How a colour looks after `change` to its light. No change gives back
    /// exactly the colour itself.
    fn relit(&self, shown: Rgb3, change: &dyn Fn(Rgb3) -> Rgb3) -> Rgb3;
}

/// A picture taken at its word.
pub struct AsShown;

impl Medium for AsShown {
    fn light(&self, shown: Rgb3) -> Rgb3 {
        shown.map(srgb_to_linear)
    }
    fn relit(&self, shown: Rgb3, change: &dyn Fn(Rgb3) -> Rgb3) -> Rgb3 {
        change(self.light(shown)).map(linear_to_srgb)
    }
}

/// Colours on a regular grid over the unit cube.
pub struct Grid {
    n: usize,
    at: Vec<Rgb3>,
}

impl Grid {
    /// The points of a grid of `n` a side, in its order: red fastest.
    pub fn points(n: usize) -> impl Iterator<Item = Rgb3> {
        let at = move |i: usize| i as f32 / (n - 1) as f32;
        (0..n * n * n).map(move |i| [at(i % n), at(i / n % n), at(i / n / n)])
    }

    pub fn new(n: usize, at: Vec<Rgb3>) -> Self {
        assert_eq!(at.len(), n * n * n, "a full grid");
        Self { n, at }
    }

    fn sample(&self, p: Rgb3) -> Rgb3 {
        let n = self.n;
        let top = (n - 1) as f32;
        let mut low = [0usize; 3];
        let mut f = [0.0f32; 3];
        for c in 0..3 {
            let v = p[c].clamp(0.0, 1.0) * top;
            low[c] = (v as usize).min(n - 2);
            f[c] = v - low[c] as f32;
        }
        let mut out = [0.0f32; 3];
        for corner in 0..8usize {
            let mut k = 1.0;
            let mut i = 0;
            for (c, step) in [1, n, n * n].into_iter().enumerate() {
                let far = corner >> c & 1;
                k *= if far == 1 { f[c] } else { 1.0 - f[c] };
                i += (low[c] + far) * step;
            }
            if k > 0.0 {
                let v = self.at[i];
                (0..3).for_each(|c| out[c] += v[c] * k);
            }
        }
        out
    }
}

/// Points a side of the grid light is read on.
pub const LIGHT_GRID: usize = 33;

/// A photograph whose light is known colour by colour.
pub struct SceneLight(Grid);

impl SceneLight {
    /// `light`: the light (linear, sRGB primaries) of the colours
    /// `Grid::points(LIGHT_GRID)`.
    pub fn new(light: Vec<Rgb3>) -> Self {
        // Kept through a curve: straight lines between points of a steep
        // linear scale would be far out.
        let curved = light
            .into_iter()
            .map(|v| v.map(|v| v.abs().powf(1.0 / STORED_GAMMA).copysign(v)))
            .collect();
        Self(Grid::new(LIGHT_GRID, curved))
    }
}

impl Medium for SceneLight {
    fn light(&self, shown: Rgb3) -> Rgb3 {
        self.0
            .sample(shown)
            .map(|v| v.abs().powf(STORED_GAMMA).copysign(v))
    }
    fn relit(&self, shown: Rgb3, change: &dyn Fn(Rgb3) -> Rgb3) -> Rgb3 {
        relit_in(self, shown, change)
    }
}

/// The colour whose light is what `change` makes of this one's, stepping to
/// it from the colour itself. All three channels at once: a vivid colour's
/// light may lie outside sRGB, less than none of one of them, and channel by
/// channel a blue ridge came out cyan.
fn relit_in(medium: &dyn Medium, shown: Rgb3, change: &dyn Fn(Rgb3) -> Rgb3) -> Rgb3 {
    let own = medium.light(shown);
    let wanted = change(own);
    if wanted == own {
        return shown;
    }
    let curve = |v: Rgb3| glam::Vec3::from(v.map(|v| v.abs().powf(1.0 / STORED_GAMMA).copysign(v)));
    let wanted = curve(wanted);
    let at = |v: glam::Vec3| curve(medium.light(v.to_array()));
    let mut v = glam::Vec3::from(shown);
    let mut now = at(v);
    let mut best = (now.distance(wanted), v);
    for _ in 0..6 {
        if best.0 < 0.002 {
            break;
        }
        // How the light changes with each channel here.
        let slope = |c: usize| {
            let mut to = v;
            let h = if v[c] > 0.5 { -0.03 } else { 0.03 };
            to[c] += h;
            (at(to) - now) / h
        };
        let slopes = glam::Mat3::from_cols(slope(0), slope(1), slope(2));
        if slopes.determinant().abs() < 1e-6 {
            break;
        }
        let step = slopes.inverse() * (wanted - now);
        v = (v + step.clamp(glam::Vec3::splat(-0.2), glam::Vec3::splat(0.2)))
            .clamp(glam::Vec3::ZERO, glam::Vec3::ONE);
        now = at(v);
        let off = now.distance(wanted);
        if off < best.0 {
            best = (off, v);
        }
    }
    best.1.to_array()
}

/// What turns a RAW's sky, kept as it is seen, into the photo's light: for
/// each colour of `Grid::points(LIGHT_GRID)`, the light over the patch's
/// `rawScale`, through the 1/2.4 curve such patches are stored in.
#[derive(Clone)]
pub struct Look(Arc<Grid>);

impl Look {
    /// The light of a colour, still through the 1/2.4 curve.
    pub fn stored(&self, shown: Rgb3) -> Rgb3 {
        self.0.sample(shown)
    }

    pub fn to_json(&self) -> Result<serde_json::Value, String> {
        let n = LIGHT_GRID as u32;
        let values = self
            .0
            .at
            .iter()
            .flat_map(|v| v.map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16))
            .collect();
        let grid: ImageBuffer<Rgb<u16>, Vec<u16>> =
            ImageBuffer::from_raw(n * n, n, values).ok_or("a full grid")?;
        png_base64(&DynamicImage::ImageRgb16(grid)).map(Into::into)
    }

    /// From a patch's data; nothing when it has none (or not a usable one).
    pub fn of_patch(data: &serde_json::Value) -> Option<Self> {
        let grid = from_base64(data.get("look")?.as_str()?)?.to_rgb32f();
        let n = LIGHT_GRID as u32;
        (grid.dimensions() == (n * n, n)).then(|| {
            Self(Arc::new(Grid::new(
                LIGHT_GRID,
                grid.pixels().map(|p| p.0).collect(),
            )))
        })
    }
}

impl Medium for Look {
    fn light(&self, shown: Rgb3) -> Rgb3 {
        self.stored(shown).map(|v| v.powf(STORED_GAMMA))
    }
    fn relit(&self, shown: Rgb3, change: &dyn Fn(Rgb3) -> Rgb3) -> Rgb3 {
        relit_in(self, shown, change)
    }
}

/// Points a side of the chart rendered to read a RAW's look, and pixels a
/// side of each of its squares.
const CHART: usize = 25;
const SQUARE: usize = 12;
/// The light the chart goes up to, in the photo's own scale: far into what
/// any profile shows as white.
pub const CHART_SCALE: f32 = 128.0;

/// The light at a point of the chart, through the storing curve: closer
/// together in the shadows, where a tone curve is steep.
fn chart_level(at: f32) -> f32 {
    at * at
}

/// How a RAW comes out on screen, both ways.
pub struct RawLight {
    /// Light (at `chart_level`) to what is seen.
    shows: Grid,
    pub look: Look,
}

/// The chart, a square for each point: patch colours for `encoding: gamma`
/// at `CHART_SCALE`, about the shape of the photo it is rendered in.
pub fn chart(photo: (u32, u32)) -> DynamicImage {
    let (across, down) = chart_cells(photo);
    let colours: Vec<Rgb<u16>> = Grid::points(CHART)
        .map(|p| Rgb(p.map(|v| (chart_level(v) * 65535.0).round() as u16)))
        .collect();
    let (w, h) = ((across * SQUARE) as u32, (down * SQUARE) as u32);
    DynamicImage::ImageRgb16(ImageBuffer::from_fn(w, h, |x, y| {
        let i = y as usize / SQUARE * across + x as usize / SQUARE;
        *colours.get(i).unwrap_or(&Rgb([0; 3]))
    }))
}

fn chart_cells(photo: (u32, u32)) -> (usize, usize) {
    let aspect = photo.0.max(1) as f32 / photo.1.max(1) as f32;
    let cells = CHART * CHART * CHART;
    let across = ((cells as f32 * aspect).sqrt().ceil() as usize).max(1);
    (across, cells.div_ceil(across))
}

impl RawLight {
    /// Read the look from the chart as rendered in the photo.
    pub fn read(rendered: &RgbImage, photo: (u32, u32)) -> Self {
        let (across, down) = chart_cells(photo);
        // Wherever each square's middle came out.
        let (sx, sy) = (
            rendered.width() as f32 / across as f32,
            rendered.height() as f32 / down as f32,
        );
        let shows: Vec<Rgb3> = (0..CHART * CHART * CHART)
            .into_par_iter()
            .map(|i| {
                let (cx, cy) = ((i % across) as f32, (i / across) as f32);
                let (x0, x1) = ((cx + 0.35) * sx, (cx + 0.65) * sx);
                let (y0, y1) = ((cy + 0.35) * sy, (cy + 0.65) * sy);
                let mut sum = [0.0f32; 3];
                let mut n = 0.0;
                for y in y0 as u32..=(y1 as u32).min(rendered.height() - 1) {
                    for x in x0 as u32..=(x1 as u32).min(rendered.width() - 1) {
                        let p = rendered.get_pixel(x, y);
                        (0..3).for_each(|c| sum[c] += p[c] as f32 / 255.0);
                        n += 1.0;
                    }
                }
                sum.map(|v| v / n)
            })
            .collect();
        let shows = Grid::new(CHART, shows);
        let look = Look(Arc::new(invert(&shows)));
        Self { shows, look }
    }

    /// How the RAW's light, in its own scale, comes out on screen.
    pub fn shown(&self, light: Rgb3) -> Rgb3 {
        self.shows
            .sample(light.map(|v| (v.max(0.0) / CHART_SCALE).powf(1.0 / STORED_GAMMA).sqrt()))
    }
}

/// How strongly a colour's light keeps to its neighbours', and how many times
/// they are settled between each other.
const KEEP_NEAR: f32 = 0.08;
const SETTLE: usize = 12;

/// For every colour, the light (through the storing curve) that comes out
/// nearest to it. A vivid colour as bright as white cannot be had from most
/// profiles, which pale what is bright: it keeps its colour and gives up a
/// little brightness.
fn invert(shows: &Grid) -> Grid {
    let greys: Vec<(f32, f32)> = (0..=400)
        .map(|i| {
            let v = i as f32 / 400.0;
            (v, shows.sample([v; 3])[1])
        })
        .collect();
    // `near`: what the colours round it come from, to keep to where the
    // colour itself does not say.
    let search = |wanted: Rgb3, from: Rgb3, near: Option<Rgb3>| -> Rgb3 {
        let off = |v: Rgb3| -> f32 {
            let s = shows.sample(v);
            let d: Rgb3 = std::array::from_fn(|c| s[c] - wanted[c]);
            let l = 0.3 * d[0] + 0.59 * d[1] + 0.11 * d[2];
            let colour: f32 = d.iter().map(|d| (d - l).powi(2)).sum();
            let away: f32 = near.map_or(0.0, |n| (0..3).map(|c| (v[c] - n[c]).powi(2)).sum());
            // The least light that looks so: near white, much more
            // light looks nearly the same.
            2.0 * colour + l * l + 1e-5 * v.iter().sum::<f32>() + KEEP_NEAR * away
        };
        let mut v = from;
        let mut best = off(v);
        if let Some(n) = near
            && off(n) < best
        {
            (best, v) = (off(n), n);
        }
        let mut step = 0.06f32;
        while step > 0.0008 {
            let mut better = false;
            // Every way each channel can go: up, down or not at all. One
            // must be able to give way to another, or near white it
            // stops with one channel far too bright.
            for way in 0..27usize {
                let to: Rgb3 = std::array::from_fn(|c| {
                    let turn = (way / [1, 3, 9][c] % 3) as f32 - 1.0;
                    (v[c] + turn * step).clamp(0.0, 1.0)
                });
                let now = off(to);
                if now < best {
                    (best, v, better) = (now, to, true);
                }
            }
            if !better {
                step *= 0.5;
            }
        }
        v
    };
    let wanted: Vec<Rgb3> = Grid::points(LIGHT_GRID).collect();
    let mut at: Vec<Rgb3> = wanted
        .par_iter()
        .map(|&wanted| {
            let grey = wanted.map(|w| {
                greys
                    .iter()
                    .find(|(_, s)| *s >= w.min(0.98))
                    .map_or(1.0, |(v, _)| *v)
            });
            search(wanted, grey, None)
        })
        .collect();
    // Vivid colours the rendering cannot reach have several answers about as
    // good, and two next to each other could take different ones: a coral sky
    // broke up into speckle. So each is found again between its neighbours.
    for _ in 0..SETTLE {
        at = (0..at.len())
            .into_par_iter()
            .map(|i| {
                let mut sum = [0.0f32; 3];
                let mut n = 0.0;
                for step in [1, LIGHT_GRID, LIGHT_GRID * LIGHT_GRID] {
                    // Both sides or neither, or an edge would pull inwards.
                    if (1..LIGHT_GRID - 1).contains(&(i / step % LIGHT_GRID)) {
                        (0..3).for_each(|c| sum[c] += at[i - step][c] + at[i + step][c]);
                        n += 2.0;
                    }
                }
                if n == 0.0 {
                    return at[i];
                }
                search(wanted[i], at[i], Some(sum.map(|v| v / n)))
            })
            .collect();
    }
    let at = at.into_iter().map(|v| v.map(chart_level)).collect();
    Grid::new(LIGHT_GRID, at)
}

fn png_base64(image: &DynamicImage) -> Result<String, String> {
    use base64::Engine as _;
    let mut png = std::io::Cursor::new(Vec::new());
    image
        .write_to(&mut png, image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    Ok(base64::engine::general_purpose::STANDARD.encode(png.get_ref()))
}

fn from_base64(png: &str) -> Option<DynamicImage> {
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::STANDARD.decode(png).ok()?;
    image::load_from_memory(&bytes).ok()
}

/// How the light changes on everything but the new sky, as a patch carries
/// it (`patchData.light`) and both engines apply it.
#[derive(Clone)]
pub struct Relight {
    /// What a fully relit pixel's light is multiplied by, in linear light
    /// with sRGB primaries.
    pub gain: Rgb3,
    /// The haze's colour: as seen, but in a RAW's patch its light, through
    /// the curve such patches are stored in.
    pub haze: Rgb3,
    /// Over the frame, 0…255: red, how far each place is relit; green, how
    /// much of the haze is mixed in.
    pub map: RgbImage,
}

impl Relight {
    pub fn to_json(&self) -> Result<serde_json::Value, String> {
        Ok(serde_json::json!({
            "gain": self.gain,
            "haze": self.haze,
            "map": png_base64(&DynamicImage::ImageRgb8(self.map.clone()))?,
        }))
    }

    /// From a patch's data; nothing when it has none (or not a usable one).
    pub fn of_patch(data: &serde_json::Value) -> Option<Self> {
        let light = data.get("light")?;
        let three = |v: &serde_json::Value| -> Option<Rgb3> {
            let v: Vec<f32> = v
                .as_array()?
                .iter()
                .filter_map(|v| v.as_f64().map(|v| v as f32))
                .filter(|v| v.is_finite() && *v >= 0.0)
                .collect();
            v.try_into().ok()
        };
        let map = from_base64(light["map"].as_str()?)?.to_rgb8();
        (map.width() > 0 && map.height() > 0).then_some(Self {
            gain: three(&light["gain"])?,
            haze: three(&light["haze"])?,
            map,
        })
    }

    /// (relit, haze), each 0…1, at a place given as fractions of the frame.
    pub fn at(&self, fx: f32, fy: f32) -> (f32, f32) {
        let (w, h) = self.map.dimensions();
        let axis = |f: f32, n: u32| {
            let v = (f * n as f32 - 0.5).clamp(0.0, (n - 1) as f32);
            let low = v as u32;
            (low, (low + 1).min(n - 1), v - low as f32)
        };
        let ((x0, x1, tx), (y0, y1, ty)) = (axis(fx, w), axis(fy, h));
        let v = |x: u32, y: u32, c: usize| self.map.get_pixel(x, y)[c] as f32;
        let mix = |c: usize| {
            let top = v(x0, y0, c) + (v(x1, y0, c) - v(x0, y0, c)) * tx;
            let low = v(x0, y1, c) + (v(x1, y1, c) - v(x0, y1, c)) * tx;
            (top + (low - top) * ty) / 255.0
        };
        (mix(0), mix(1))
    }

    /// One pixel's light under the new sky. `haze`: its colour as light.
    pub fn on(&self, light: Rgb3, haze: Rgb3, (by, mist): (f32, f32)) -> Rgb3 {
        std::array::from_fn(|c| {
            light[c] * (1.0 + by * (self.gain[c] - 1.0)) * (1.0 - mist) + haze[c] * mist
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up rendering, as a camera profile's: brighter, curved, a
    /// little crossed over between channels, and paler the brighter.
    fn render(light: Rgb3) -> Rgb3 {
        let mix = |a: f32, b: f32, c: f32| 0.9 * a + 0.07 * b + 0.03 * c;
        let v = [
            mix(light[0], light[1], light[2]),
            mix(light[1], light[0], light[2]),
            mix(light[2], light[1], light[0]),
        ];
        v.map(|v| linear_to_srgb(1.0 - (-1.6 * v).exp()))
    }

    #[test]
    fn a_raws_look_is_read_from_the_chart_and_undone() {
        let photo = (600, 400);
        let chart = chart(photo).to_rgb16();
        let rendered = RgbImage::from_fn(chart.width(), chart.height(), |x, y| {
            let light = chart
                .get_pixel(x, y)
                .0
                .map(|v| (v as f32 / 65535.0).powf(STORED_GAMMA) * CHART_SCALE);
            Rgb(render(light).map(|v| (v * 255.0).round() as u8))
        });
        let raw = RawLight::read(&rendered, photo);
        // As a patch carries it.
        let look = Look::of_patch(&serde_json::json!({"look": raw.look.to_json().unwrap()}))
            .expect("the look comes back");
        for shown in [
            [0.3f32, 0.5, 0.8],
            [0.85, 0.6, 0.4],
            [0.97, 0.94, 0.9],
            [0.9, 0.93, 0.98],
            [0.5; 3],
            [0.06, 0.07, 0.1],
            [0.95; 3],
        ] {
            let light = look.light(shown).map(|v| v * CHART_SCALE);
            for back in [render(light), raw.shown(light)] {
                for c in 0..3 {
                    assert!(
                        (back[c] - shown[c]).abs() < 0.025,
                        "{shown:?} came out {back:?}"
                    );
                }
            }
        }
    }

    /// Colours next to each other must come out next to each other, those
    /// the rendering cannot reach included: where they did not, a coral sky
    /// broke up into two-tone speckle.
    #[test]
    fn a_raws_look_has_no_jumps() {
        let photo = (600, 400);
        let chart = chart(photo).to_rgb16();
        let rendered = RgbImage::from_fn(chart.width(), chart.height(), |x, y| {
            let light = chart
                .get_pixel(x, y)
                .0
                .map(|v| (v as f32 / 65535.0).powf(STORED_GAMMA) * CHART_SCALE);
            Rgb(render(light).map(|v| (v * 255.0).round() as u8))
        });
        let raw = RawLight::read(&rendered, photo);
        let out = |c: Rgb3| raw.shown(raw.look.light(c).map(|v| v * CHART_SCALE));
        let mut worst = (0.0f32, [0.0; 3], 0);
        // Skies are at least half bright, and not neon.
        for i in 0..14 * 14 * 14 {
            let at = [i % 14, i / 14 % 14, i / 196].map(|v| 0.35 + v as f32 * 0.047);
            for c in 0..3 {
                let mut to = at;
                to[c] += 0.01;
                let (a, b) = (out(at), out(to));
                let jump = (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f32::max);
                if jump > worst.0 {
                    worst = (jump, at, c);
                }
            }
        }
        assert!(worst.0 < 0.03, "a hundredth more gave {worst:?}");
    }

    #[test]
    fn no_change_of_light_changes_nothing() {
        let scene = SceneLight::new(
            Grid::points(LIGHT_GRID)
                .map(|p| p.map(|v| srgb_to_linear(v) * 1.7 / (1.6 - srgb_to_linear(v))))
                .collect(),
        );
        for v in [[0.2f32, 0.5, 0.9], [0.0; 3], [1.0; 3]] {
            assert_eq!(scene.relit(v, &|l| l), v);
        }
        // Half the light, in the scene, is half the light there.
        let v = [0.6, 0.5, 0.3];
        let (own, half) = (
            scene.light(v),
            scene.light(scene.relit(v, &|l| l.map(|l| l * 0.5))),
        );
        for c in 0..3 {
            assert!((half[c] / own[c] - 0.5).abs() < 0.02, "{own:?} -> {half:?}");
        }
    }
}
