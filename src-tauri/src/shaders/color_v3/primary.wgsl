fn cube_root(v: vec3<f32>) -> vec3<f32> { return sign(v)*pow(abs(v),vec3<f32>(1.0/3.0)); }
// The colour mixer's strength (stops per unit of a band's slider/100):
// fitted to Lightroom's Color Mixer exports of the chart.
const MIXER_SATURATE: f32 = 0.8;
const MIXER_LIGHTEN: f32 = 0.55;
const MIXER_DARKEN: f32 = 0.85;

// The grading wheels' strength against Lightroom's (see grade's wheels).
const GRADE_SHADOWS: f32 = 0.87;
const GRADE_MIDTONES: f32 = 1.1;
const GRADE_HIGHLIGHTS: f32 = 0.9;
const GRADE_GLOBAL: f32 = 1.1;

// Oklab's cone-space -> Lab matrix and its inverse. These describe Oklab
// itself, so they hold whatever RGB basis the cone values came from; only the
// RGB -> LMS half depends on the primaries.
fn lms_to_lab(lms: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(lms,vec3<f32>(0.2104542553,0.7936177850,-0.0040720468)),dot(lms,vec3<f32>(1.9779984951,-2.4285922050,0.4505937099)),dot(lms,vec3<f32>(0.0259040371,0.7827717662,-0.8086757660)));
}
fn lab_to_lms(lab:vec3<f32>) -> vec3<f32> {
    let v=vec3<f32>(lab.x+0.3963377774*lab.y+0.2158037573*lab.z,lab.x-0.1055613458*lab.y-0.0638541728*lab.z,lab.x-0.0894841775*lab.y-1.2914855480*lab.z);
    return v*v*v;
}
// Working RGB straight to Oklab. Routing through sRGB first gives the same
// numbers — the matrices compose — so this is the same transform written
// without the detour, and two mat3 products per pixel cheaper.
fn to_lab_work(rgb: vec3<f32>) -> vec3<f32> {
    return lms_to_lab(cube_root(parameters.work_to_lms*rgb));
}
fn from_lab_work(lab: vec3<f32>) -> vec3<f32> {
    return parameters.lms_to_work*lab_to_lms(lab);
}
// The output stage works in the destination's own primaries, so it keeps the
// fixed linear-sRGB cone matrix rather than the working-space one.

// The strongest blues (a blue stage light, a laser, a finished picture's pure
// blue taken back through Resolve's input transform) are beyond what an eye
// can see: one cone response, or the luminance itself, comes out negative. A
// cube root of that swings the hue to aqua and doubles the chroma, with a
// hard edge around it. Such a colour is brought just inside, along the line
// to its own grey, for as long as it is being edited, and taken back out the
// same distance after. Every colour a camera or sRGB can hold is left alone.
const CONE_KNEE: f32 = 0.12;
const CONE_FLOOR: f32 = 0.04;
const LUMA_KNEE: f32 = 0.2;
const LUMA_FLOOR: f32 = 0.08;
fn eased(v: f32, knee: f32, floor_: f32) -> f32 {
    return floor_ + (knee - floor_) * exp((v - knee) / (knee - floor_));
}
/// Is this a finished picture, whose white stands far above its other tones: a
/// JPEG, or a RAW as its camera profile shows it?
fn is_finished() -> bool { return parameters.domain.y > 0u; }
fn own_grey(rgb: vec3<f32>) -> f32 {
    return dot(max(rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}
/// A working-space colour made fit to edit in Lab, and what `finish_edit`
/// needs to take it back: its Lab, its grey and how far it was brought in.
///
/// `spent` is how nearly a finished picture's blue is already all the blue a
/// screen has (0..1): a boost in Lab only turns it pale or purple, so that
/// share of a boost is made on screen values instead (`boost_on_screen`).
struct Editable { lab: vec3<f32>, grey: f32, scale: f32, least: f32, spent: f32 }
fn editable(rgb: vec3<f32>) -> Editable {
    let grey = own_grey(rgb);
    let cones = parameters.work_to_lms * rgb;
    let least = min(cones.x, min(cones.y, cones.z));
    if grey <= 1e-6 { return Editable(lms_to_lab(cube_root(cones)), grey, 1.0, -1e6, 0.0); }
    let r = least / grey;
    var spent = 0.0;
    if is_finished() && rgb.b > max(rgb.r, rgb.g) {
        // The strongest blues at any brightness, and any blue near full
        // brightness: a sky in a JPEG.
        let blue = smoothstep(0.0, 0.4, 1.0 - max(rgb.r, rgb.g) / rgb.b);
        // A RAW's darker blues rise as they gain colour and its bright ones
        // fall, so it goes from the one to the other over a longer way.
        let from_to = select(vec2<f32>(0.1, 0.7), vec2<f32>(0.5, 0.9), parameters.domain.x == 1u);
        let bright = smoothstep(from_to.x, from_to.y, to_display_domain(rgb).b);
        spent = max(1.0 - smoothstep(0.25, 0.45, r), bright * blue);
    }
    if r >= CONE_KNEE { return Editable(lms_to_lab(cube_root(cones)), grey, 1.0, CONE_KNEE, spent); }
    let scale = (1.0 - eased(r, CONE_KNEE, CONE_FLOOR)) / (1.0 - r);
    return Editable(to_lab_work(vec3<f32>(grey) + (rgb - vec3<f32>(grey)) * scale), grey, scale, r, spent);
}
fn finish_edit(start: Editable, lab: vec3<f32>) -> vec3<f32> {
    var rgb = from_lab_work(lab);
    if start.scale != 1.0 {
        let lightness = max(lab.x, 0.0) / max(start.lab.x, 1e-4);
        let grey = vec3<f32>(start.grey * lightness * lightness * lightness);
        // As much of the way back out as there is colour left.
        let left = clamp(length(lab.yz) / max(length(start.lab.yz), 1e-4), 0.0, 1.0);
        rgb = grey + (rgb - grey) * mix(1.0, 1.0 / start.scale, left);
    }
    // An edit carries no colour much further out than it already was: there
    // is nothing there to show, and the rendering turns it pale or black.
    let grey = own_grey(rgb);
    if grey <= 1e-6 { return rgb; }
    let cones = parameters.work_to_lms * rgb;
    let r = min(cones.x, min(cones.y, cones.z)) / grey;
    if r >= start.least { return rgb; }
    let held = eased(r, start.least, start.least - (CONE_KNEE - CONE_FLOOR));
    return vec3<f32>(grey) + (rgb - vec3<f32>(grey)) * ((1.0 - held) / (1.0 - r));
}
/// Luminance, held above zero for the same colours.
fn work_luminance(rgb: vec3<f32>) -> f32 {
    let y = dot(rgb, vec3<f32>(0.27411851, 0.87363190, -0.14775041));
    let grey = own_grey(rgb);
    if grey <= 1e-6 || y >= LUMA_KNEE * grey { return y; }
    return grey * eased(y / grey, LUMA_KNEE, LUMA_FLOOR);
}
/// More colour (`saturate` >= 1) with the brightest channel held, and lighter
/// (`lighten` >= 1) toward white, on the values the screen shows.
fn boost_on_screen(rgb: vec3<f32>, saturate_by: f32, lighten: f32) -> vec3<f32> {
    if saturate_by <= 1.0 && lighten <= 1.0 { return rgb; }
    var shown = linear_to_srgb(to_display_domain(rgb));
    let brightest = vec3<f32>(max(shown.r, max(shown.g, shown.b)));
    shown = max(brightest - (brightest - shown) * saturate_by, vec3<f32>(0.0));
    shown = vec3<f32>(1.0) - (vec3<f32>(1.0) - shown) / lighten;
    return from_display_domain(srgb_to_linear(shown));
}
/// How much of a boost in colour a pixel takes: all of it, but less and less
/// toward white in a finished picture. Its last few steps below white stand
/// for a great range of light, so a tint of one step in 255 there would
/// otherwise come out as pure colour.
fn colour_room(rgb: vec3<f32>) -> f32 {
    if !is_finished() { return 1.0; }
    let shown = to_display_domain(rgb);
    return 1.0 - smoothstep(0.6, 1.0, min(shown.r, min(shown.g, shown.b)));
}
fn to_lab_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return lms_to_lab(cube_root(vec3<f32>(dot(rgb,vec3<f32>(0.4122214708,0.5363325363,0.0514459929)),dot(rgb,vec3<f32>(0.2119034982,0.6806995451,0.1073969566)),dot(rgb,vec3<f32>(0.0883024619,0.2817188376,0.6299787005)))));
}
fn from_lab_srgb(lab:vec3<f32>) -> vec3<f32> {
    let t=lab_to_lms(lab);
    return vec3<f32>(dot(t,vec3<f32>(4.0767416621,-3.3077115913,0.2309699292)),dot(t,vec3<f32>(-1.2684380046,2.6097574011,-0.3413193965)),dot(t,vec3<f32>(-0.0041960863,-0.7034186147,1.7076147010)));
}
fn tone_curve(y:f32) -> f32 {
    let x=log2(1.0+16.0*y)/log2(17.0);
    var mapped=0.0;
    if x>=1.0 {
        // Continue the terminal tangent, never clamp scene highlights.
        mapped=1.0+(x-1.0)*parameters.curve[4].y;
    } else {
        let i=min(u32(x*4.0),3u);
        let t=x*4.0-f32(i);
        let a=parameters.curve[i]; let b=parameters.curve[i+1u];
        mapped=(2.0*t*t*t-3.0*t*t+1.0)*a.x+(t*t*t-2.0*t*t+t)*a.y*0.25+(-2.0*t*t*t+3.0*t*t)*b.x+(t*t*t-t*t)*b.y*0.25;
    }
    return (exp2(mapped*log2(17.0))-1.0)/16.0;
}
// One channel through its curve, in DaVinci Intermediate: the encoding
// Resolve's curves act in, so a channel curve here bends the same values a
// Resolve curve would. Monotone cubic between the knots; beyond the ends the
// end tangents continue, so values outside the encoding are not clamped.
fn channel_curve(v: f32, channel: u32) -> f32 {
    let base = channel * 5u;
    let x = encode_intermediate(v);
    var y = 0.0;
    if x >= 1.0 {
        y = 1.0 + (x - 1.0) * parameters.channel_curves[base + 4u].y;
    } else if x <= 0.0 {
        y = x * parameters.channel_curves[base].y;
    } else {
        let i = min(u32(x * 4.0), 3u);
        let t = x * 4.0 - f32(i);
        let a = parameters.channel_curves[base + i];
        let b = parameters.channel_curves[base + i + 1u];
        y = (2.0*t*t*t - 3.0*t*t + 1.0) * a.x + (t*t*t - 2.0*t*t + t) * a.y * 0.25
            + (-2.0*t*t*t + 3.0*t*t) * b.x + (t*t*t - t*t) * b.y * 0.25;
    }
    return decode_component(y, 2u);
}

// Curves on the tones on screen, as Lightroom's: `x` (a grey's DaVinci
// Intermediate value) is looked up as the tone the rendering shows it at,
// that tone goes through the curve, and `x` moves to the value shown there.
// Black and white stay where they are, whatever the rendering.
fn screen_tone(i: u32) -> f32 {
    return parameters.screen_tones[i / 4u][i % 4u];
}
fn value_shown_at(tone: f32) -> f32 {
    var low = 0u;
    var high = 256u;
    while high - low > 1u {
        let mid = (low + high) / 2u;
        if screen_tone(mid) < tone { low = mid; } else { high = mid; }
    }
    let a = screen_tone(low);
    let b = screen_tone(high);
    return (f32(low) + clamp((tone - a) / max(b - a, 1e-9), 0.0, 1.0)) / 256.0;
}
// `which`: 0 the luminance curve, 1 to 3 red, green and blue.
fn screen_curve(v: f32, which: u32) -> f32 {
    let x = encode_intermediate(v);
    // Past white on screen, every value moves as white's edge does, so the
    // room above it survives and nothing jumps.
    let at = clamp(x, 0.0, parameters.screen_white.x) * 256.0;
    let step = min(u32(at), 255u);
    let tone = mix(screen_tone(step), screen_tone(step + 1u), at - f32(step));
    let i = min(u32(tone * 4.0), 3u);
    let t = tone * 4.0 - f32(i);
    var a = parameters.curve[i];
    var b = parameters.curve[i + 1u];
    if which > 0u {
        a = parameters.channel_curves[(which - 1u) * 5u + i];
        b = parameters.channel_curves[(which - 1u) * 5u + i + 1u];
    }
    let bent = (2.0*t*t*t - 3.0*t*t + 1.0) * a.x + (t*t*t - 2.0*t*t + t) * a.y * 0.25
        + (-2.0*t*t*t + 3.0*t*t) * b.x + (t*t*t - t*t) * b.y * 0.25;
    return decode_component(x + value_shown_at(bent) - value_shown_at(tone), 2u);
}

// Brightness: the midtones on screen, black and white kept, by one gain on all
// channels so the colour stays its own. It is judged as Exposure is, by weights
// that are all positive, and runs after it.
fn brightness_shown(rgb: vec3<f32>) -> vec3<f32> {
    let amount = parameters.basic[1].w;
    if amount == 0.0 { return rgb; }
    let y = own_grey(rgb);
    if y <= 1e-6 { return rgb; }
    let x = encode_intermediate(y);
    let at = clamp(x, 0.0, parameters.screen_white.x) * 256.0;
    let step = min(u32(at), 255u);
    let tone = mix(screen_tone(step), screen_tone(step + 1u), at - f32(step));
    let light = srgb_to_linear(vec3<f32>(tone)).x;
    // The previous engine's strength: most of it bends the midtones, a little
    // is plain gain.
    let k = exp2(-amount * 0.95 * 1.2);
    let bent = clamp(light / (light + (1.0 - light) * k) * exp2(amount * 0.05), 0.0, 1.0);
    let moved = linear_to_srgb(vec3<f32>(bent)).x;
    let aim = decode_intermediate(x + value_shown_at(moved) - value_shown_at(tone));
    return rgb * (max(aim, 0.0) / y);
}

// The colour mixer as Lightroom's works (mixer.rs says how it was found):
// hue, saturation and value of light in ProPhoto's primaries, where that light
// is what a grey shown at the same tone has there.
const WORK_TO_PROPHOTO = mat3x3<f32>(0.93205813, 0.03579530, -0.09302656, 0.02791727, 1.21370567, -0.11138271, 0.04002460, -0.24950097, 1.20440927);
const PROPHOTO_TO_WORK = mat3x3<f32>(1.06984969, -0.01484798, 0.08126027, -0.02841118, 0.84028436, 0.07551433, -0.04143851, 0.17456362, 0.84322540);
const SRGB_TO_PROPHOTO = mat3x3<f32>(0.52929104, 0.09838065, 0.01687534, 0.33014709, 0.87344278, 0.11765941, 0.14056187, 0.02817657, 0.86546524);
const PROPHOTO_TO_SRGB = mat3x3<f32>(2.03434553, -0.22886357, -0.00855300, -0.72763279, 1.23179645, -0.15327409, -0.30671274, -0.00293288, 1.16182709);
fn mixer_light(i: u32) -> f32 {
    return parameters.mixer_light[i / 4u][i % 4u];
}
/// The dark end's straight line, and white's: light there and scene value.
struct MixerEnds { dark: f32, white: f32, white_scene: f32 }
fn mixer_light_at(x: f32) -> f32 {
    let at = clamp(x, 0.0, 1.0) * 256.0;
    let step = min(u32(at), 255u);
    return mix(mixer_light(step), mixer_light(step + 1u), at - f32(step));
}
fn mixer_ends() -> MixerEnds {
    let x = parameters.screen_white.x;
    return MixerEnds(max(mixer_light(1u), 1e-9) / decode_intermediate(1.0 / 256.0), mixer_light_at(x),
        decode_intermediate(x));
}
fn mixer_seen(v: f32, ends: MixerEnds) -> f32 {
    let x = encode_intermediate(v);
    if v >= ends.white_scene { return ends.white * v / ends.white_scene; }
    if x <= 1.0 / 256.0 { return v * ends.dark; }
    return mixer_light_at(x);
}
fn mixer_unseen(light: f32, ends: MixerEnds) -> f32 {
    if light >= ends.white { return ends.white_scene * light / ends.white; }
    if light <= mixer_light(1u) { return light / ends.dark; }
    var low = 1u;
    var high = 256u;
    while high - low > 1u {
        let mid = (low + high) / 2u;
        if mixer_light(mid) < light { low = mid; } else { high = mid; }
    }
    let a = mixer_light(low);
    let b = mixer_light(high);
    return decode_intermediate((f32(low) + clamp((light - a) / max(b - a, 1e-9), 0.0, 1.0)) / 256.0);
}
/// How much of an effect a value of light takes: little in the dark.
fn mixer_rise(v: f32, power: f32, half: f32) -> f32 {
    let p = pow(max(v, 1e-6), power);
    return p / (p + pow(half, power));
}
/// And falls off again in light stronger than the screen shows.
fn mixer_fall(v: f32, power: f32, half: f32) -> f32 {
    return 1.0 - mixer_rise(v, power, half);
}
/// How much the mixer darkens a colour (0..1): less the paler it looks.
fn pale_room(rgb: vec3<f32>) -> f32 {
    if !is_finished() { return 1.0; }
    let shown = to_display_domain(rgb);
    return 1.0 - smoothstep(0.15, 0.8, min(shown.r, min(shown.g, shown.b)));
}
/// Light as the mixer sees it (ProPhoto), mixed.
///
/// `room` (0..1) eases darkening off toward white. Lightroom's does not, and
/// there the least tint counts as a strong colour: a pale pink cloud came out
/// in dark patches.
fn mixed(light: vec3<f32>, room: f32) -> vec3<f32> {
    let top = max(light.r, max(light.g, light.b));
    let spread = top - min(light.r, min(light.g, light.b));
    if top <= 1e-6 || spread <= 1e-6 * top { return light; }
    var sector = (light.r - light.g) / spread + 4.0;
    if top == light.r { sector = (light.g - light.b) / spread; }
    else if top == light.g { sector = (light.b - light.r) / spread + 2.0; }
    let hue = (sector * 60.0 + 360.0) % 360.0;
    let centers = array<f32, 8>(0.4, 28.0, 54.6, 97.5, 158.0, 231.5, 272.6, 331.6);
    var band = vec3<f32>(0.0);
    for (var i = 0u; i < 8u; i++) {
        let next = (i + 1u) % 8u;
        let span = (centers[next] - centers[i] + 360.0) % 360.0;
        let along = (hue - centers[i] + 360.0) % 360.0;
        if along < span {
            let share = sin(along / span * 1.57079633);
            band = mix(parameters.bands[i].xyz, parameters.bands[next].xyz, share * share);
        }
    }
    if all(band == vec3<f32>(0.0)) { return light; }
    // Past what ProPhoto holds, a colour keeps the saturation it has.
    let own = spread / top;
    let held = min(own, 1.0);
    var saturation = own;
    if band.y > 0.0 {
        saturation = max(own, 1.0 - pow(1.0 - held, 1.0 + band.y * 1.768 * mixer_rise(top, 1.459, 0.042) * mixer_fall(top, 1.515, 1.101)));
    }
    let turned = (hue + band.x + 360.0) / 60.0;
    let k = (vec3<f32>(5.0, 3.0, 1.0) + turned) % vec3<f32>(6.0);
    var made = vec3<f32>(top)
        - top * saturation * clamp(min(k, vec3<f32>(4.0) - k), vec3<f32>(0.0), vec3<f32>(1.0));
    if band.y < 0.0 {
        made = mix(made, vec3<f32>(top * max(1.0 - 0.5 * saturation, 0.25)), min(-band.y, 1.0));
    }
    if band.z == 0.0 { return made; }
    var gain = 1.0 + band.z * 1.351 * pow(held, 0.712) * mixer_rise(top, 1.307, 0.065);
    var keeps = 0.352 * mixer_rise(top, 3.415, 0.286);
    if band.z < 0.0 {
        gain = exp2(band.z * room * 6.223 * pow(held, 0.710) * mixer_rise(top, 0.954, 0.524) * mixer_fall(top, 7.396, 1.193));
        keeps = 2.391 * mixer_rise(top, 4.124, 1.103);
    }
    // Bright light keeps its amount of colour as it moves, so a pale colour
    // turns richer as it darkens; dark light keeps its saturation.
    made *= gain;
    let brightest = max(made.r, max(made.g, made.b));
    let has = (brightest - min(made.r, min(made.g, made.b))) / max(brightest, 1e-9);
    let wants = min(has * pow(gain, -keeps), max(has, 1.0));
    let rich = vec3<f32>(brightest) - (vec3<f32>(brightest) - made) * (wants / max(has, 1e-6));
    // But darkened no richer than a screen shows: past that a channel runs
    // out, and the glow round a lamp got a ring of flat pure blue.
    if band.z < 0.0 {
        let before = max(PROPHOTO_TO_SRGB * made, vec3<f32>(0.0));
        let after = PROPHOTO_TO_SRGB * rich;
        let far = select(vec3<f32>(1.0), before / max(before - after, vec3<f32>(1e-9)), after < vec3<f32>(0.0));
        made = mix(made, rich, min(far.r, min(far.g, far.b)));
    } else {
        made = rich;
    }
    // Brightened past white, a colour fades to white evenly: cut channel by
    // channel, bright skin turned yellow as its red ran out.
    let white = max(mixer_light_for(vec3<f32>(1.0)).x, top);
    if band.z > 0.0 && brightest > white {
        made = mix(vec3<f32>(white), made * (white / brightest), white / brightest);
    }
    return made;
}
/// `mixer::light_for`, and back (a few steps of Newton's).
fn mixer_light_for(shown: vec3<f32>) -> vec3<f32> {
    return shown * exp(shown * (shown * (shown * 0.523 + -0.490) + 0.320));
}
fn mixer_shown_for(light: vec3<f32>) -> vec3<f32> {
    var x = clamp(light, vec3<f32>(0.0), vec3<f32>(1.0));
    for (var i = 0u; i < 5u; i++) {
        let g = x * (x * (x * 0.523 + -0.490) + 0.320);
        let slope = exp(g) * (1.0 + x * (x * (x * 1.569 + -0.980) + 0.320));
        x = clamp(x - (x * exp(g) - light) / slope, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return x;
}
fn mixer_as_lightroom(rgb: vec3<f32>) -> vec3<f32> {
    let room = pale_room(rgb);
    if is_finished() {
        // On the values the screen shows: a stage light too strong or too
        // vivid for one is mixed as the colour it is seen as.
        let shown = to_display_domain(rgb);
        let light = mixer_light_for(max(SRGB_TO_PROPHOTO * shown, vec3<f32>(0.0)));
        let made = mixed(light, room);
        if all(made == light) { return rgb; }
        let to = clamp(PROPHOTO_TO_SRGB * mixer_shown_for(made), vec3<f32>(0.0), vec3<f32>(1.0));
        // What no screen shows goes as the colour is moved away from it. Next
        // to black it is the rendering's rounding, and stays.
        let moved = length(to - shown) / max(length(shown), 0.03);
        return from_display_domain(to) + (rgb - from_display_domain(shown)) * (1.0 - smoothstep(0.0, 0.1, moved));
    }
    // On the light a grey of each channel's value has.
    let ends = mixer_ends();
    let scene = WORK_TO_PROPHOTO * rgb;
    let light = vec3<f32>(mixer_seen(scene.r, ends), mixer_seen(scene.g, ends), mixer_seen(scene.b, ends));
    let made = mixed(light, room);
    if all(made == light) { return rgb; }
    return PROPHOTO_TO_WORK
        * vec3<f32>(mixer_unseen(made.r, ends), mixer_unseen(made.g, ends), mixer_unseen(made.b, ends));
}

// The Basic panel, shared with the previous engine and run through its own
// functions (tone_v2.wgsl) in its order — EV shift, brightness, then
// contrast, shadows, whites and blacks, then highlights — on linear sRGB, the
// space they were written and tuned in. `rgb` arrives before the EV shift.
//
// Where they run depends on what the previous engine gave them. A RAW file's
// scene values: here too. A rendered picture's display values: here, the
// display values Resolve's rendering makes of the scene data, and back
// through Resolve's input transform afterwards. Those controls were never
// given values past white for such a picture — its brightness curve, handed
// one, breaks into bands — and at neutral the round trip is skipped, so an
// unedited picture is untouched.
// The four tone zones: Blacks, Shadows, Highlights, Whites, with Lightroom's
// measured strength (tone_zones_table.rs, fitted by tools/fit_lighting.py;
// docs/tone-zones.md). Each slider moves its part of the tonal range, judged
// on the tonal key: the working values' brightness in DaVinci Intermediate, a
// mix of the pixel's own and an edge-aware regional average of the unedited
// picture (so texture rides along and a dark subject against a bright sky
// lifts without a halo), per zone (ZONE_STYLE in plan.rs). The zones apply
// in order, each on the previous result; every step is monotone, so no
// combination of sliders can reverse tones. A zone moves a pixel by one gain
// on all three channels (hues stay put; where no gain can reach, pure black
// under a Blacks lift, the rest is filled in neutral), or, where Lightroom's
// colour calls for it, each channel along the zone's curve on its own.
// Brightness here weighs the channels with weights that are all positive
// (Rec.709's, on the working values): the working space's own luminance
// weighs blue negatively, so a deep blue or violet read as nearly black and
// Shadows crushed or lifted it as one, in blotches. Greys read the same.
fn shadow_key(working: vec3<f32>) -> f32 {
    let y = dot(max(working, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    if y <= 0.00262409 { return y * 10.44426855; }
    return (log2(y + 0.0075) + 7.0) * 0.07329248;
}
// One zone's offset at key `k`, for a slider in -1..1. Strength follows the
// tables at 50 and 100 (it doesn't grow evenly with the slider, as in
// Lightroom), straight between them and toward zero.
fn zone_offset(k: f32, zone: u32, amount: f32) -> f32 {
    if amount == 0.0 { return 0.0; }
    // Read where this photo's tones put it (PhotoTones in plan.rs).
    let x = clamp(k + parameters.zone_adapt[0][zone], 0.0, 1.0) * 64.0;
    // At the top knot i stays 63 and the fraction reaches one.
    let i = min(u32(floor(x)), 63u);
    let f = x - f32(i);
    var full: vec4<f32>;
    var half: vec4<f32>;
    if amount > 0.0 {
        full = mix(parameters.zone_lift[i], parameters.zone_lift[i + 1u], f);
        half = mix(parameters.zone_lift_half[i], parameters.zone_lift_half[i + 1u], f);
    } else {
        full = mix(parameters.zone_cut[i], parameters.zone_cut[i + 1u], f);
        half = mix(parameters.zone_cut_half[i], parameters.zone_cut_half[i + 1u], f);
    }
    let a = abs(amount);
    var strength = parameters.zone_adapt[2][zone];
    if amount > 0.0 { strength = parameters.zone_adapt[1][zone]; }
    if a <= 0.5 { return a * 2.0 * half[zone] * strength; }
    return mix(half[zone], full[zone], a * 2.0 - 1.0) * strength;
}
// The sliders in -1..1. The shared parser hands them over divided by 120
// (Shadows, Highlights), 30 (Whites) and 40 (Blacks).
fn zone_amounts() -> vec4<f32> {
    return clamp(vec4<f32>(parameters.basic[1].z * 0.4, parameters.basic[1].x * 1.2,
        parameters.basic[0].w * 1.2, parameters.basic[1].y * 0.3), vec4<f32>(-1.0), vec4<f32>(1.0));
}
// Contrast: a curve on each channel's DaVinci Intermediate value, the way
// Resolve applies contrast (one curve per channel, so colours gain or lose
// saturation with it, as there), with the strength and shape of
// Lightroom's, measured (tools/adobe_lighting.py). Tables at 50 and 100 on
// both sides; the pivot slides the curve along the tonal range.
fn contrast_offset(x: f32, amount: f32) -> f32 {
    let p = clamp(x - (parameters.basic[0].z - 0.5) * 0.5, 0.0, 1.0) * 64.0;
    let i = min(u32(floor(p)), 63u);
    let row = mix(parameters.contrast[i], parameters.contrast[i + 1u], p - f32(i));
    let a = abs(amount);
    var half = row.x;
    var full = row.y;
    if amount < 0.0 { half = row.z; full = row.w; }
    if a <= 0.5 { return a * 2.0 * half; }
    return mix(half, full, a * 2.0 - 1.0);
}
// Exposure: Lightroom's, measured. Its change for a tone is much the same
// curve on every photo, judged by the tone before exposure: shadows and
// midtones move more than a plain gain would move them, the brightest tones
// less (brightening doesn't wash out the top; darkening holds white near
// white). So the table takes each pixel's unexposed tonal key straight to
// its exposed one (tables at 1 and 2.5 stops; beyond 2.5 a plain gain
// carries on), reached by scaling the exposed pixel: the gain in basic_v2
// supplies only its colour, whatever domain it ran in. Not local, as
// Lightroom's isn't. Then Lightroom's colour: a little less saturation per
// stop brightening, a little more darkening (EXPOSURE_COLOUR in plan.rs).
fn apply_exposure_shape(rgb: vec3<f32>, unexposed: vec3<f32>) -> vec3<f32> {
    let stops = parameters.tone.x;
    if stops == 0.0 { return rgb; }
    // Brightness by weights that are all positive: the working space's own
    // luminance weighs blue negatively, so a saturated blue reads near zero
    // and the scaling below would jump there. Greys read the same either way.
    let weights = vec3<f32>(0.2126, 0.7152, 0.0722);
    let y = dot(max(rgb, vec3<f32>(0.0)), weights);
    if y <= 1e-6 { return rgb; }
    let k = encode_intermediate(dot(max(unexposed, vec3<f32>(0.0)), weights));
    let p = clamp(k, 0.0, 1.0) * 64.0;
    let i = min(u32(floor(p)), 63u);
    let row = mix(parameters.exposure_shape[i], parameters.exposure_shape[i + 1u], p - f32(i));
    let a = abs(stops);
    var one = row.x;
    var more = row.y;
    if stops < 0.0 { one = row.z; more = row.w; }
    var d: f32;
    if a <= 1.0 { d = a * one; } else { d = mix(one, more, min((a - 1.0) / 1.5, 1.0)); }
    var aim = max(decode_intermediate_soft(k + d), 0.0);
    if a > 2.5 { aim = aim * exp2(sign(stops) * (a - 2.5)); }
    var exposed = rgb * (aim / y);
    if parameters.domain.x == 1u && stops > 0.0 {
        // A finished picture is exposed on screen values, where each channel
        // runs into white on its own: a pale sky went cyan or yellow on its
        // way there. Near white the pixel keeps its own colour instead,
        // which the rendering then fades to white, as a RAW's does.
        let before = max(unexposed, vec3<f32>(0.0));
        let own = before * (aim / max(dot(before, weights), 1e-6));
        let peak = channel_key(max(own.r, max(own.g, own.b)));
        exposed = mix(exposed, own, smoothstep(0.54, 0.66, peak));
    }
    var per_stop = parameters.exposure_colour.x;
    if stops < 0.0 { per_stop = parameters.exposure_colour.y; }
    if per_stop == 0.0 { return exposed; }
    // Lightroom's colour change levels off: what one stop does, more does too.
    let s = max(1.0 + per_stop * min(a, 1.0), 0.0);
    let logged = vec3<f32>(channel_key(exposed.r), channel_key(exposed.g), channel_key(exposed.b));
    let l = dot(logged, vec3<f32>(0.2126, 0.7152, 0.0722));
    let mixed = vec3<f32>(l) + (logged - vec3<f32>(l)) * s;
    return max(vec3<f32>(decode_intermediate_soft(mixed.r), decode_intermediate_soft(mixed.g), decode_intermediate_soft(mixed.b)), vec3<f32>(0.0));
}
fn apply_contrast(rgb: vec3<f32>) -> vec3<f32> {
    let amount = clamp(parameters.basic[0].y, -1.0, 1.0);
    if amount == 0.0 { return rgb; }
    var out = rgb;
    for (var c = 0u; c < 3u; c++) {
        let x = encode_intermediate(rgb[c]);
        out[c] = decode_intermediate_soft(x + contrast_offset(x, amount));
    }
    return out;
}

// Resolve's Saturation, measured: a mix toward Rec.709 luma of the DaVinci
// Intermediate log values, by exactly 1 + slider/100 (fitted 0.005, 0.503,
// 1.499, 1.995 at -100, -50, +50, +100 on the chart; 0.3 level residual).
// Greys are untouched; the log-domain mix is why saturated brights darken
// a little as they saturate, as they do in Resolve.
fn resolve_saturation(rgb: vec3<f32>) -> vec3<f32> {
    let s = parameters.color.x;
    // A RAW on a camera profile has Lightroom's instead (RAW_SATURATION).
    if s == 1.0 || parameters.basic_flags.w == 1u { return rgb; }
    let logged = vec3<f32>(channel_key(rgb.r), channel_key(rgb.g), channel_key(rgb.b));
    let y = dot(logged, vec3<f32>(0.2126, 0.7152, 0.0722));
    let mixed = y + (logged - vec3<f32>(y)) * s;
    return max(vec3<f32>(decode_intermediate_soft(mixed.r), decode_intermediate_soft(mixed.g), decode_intermediate_soft(mixed.b)), vec3<f32>(0.0));
}
// Lightroom's Saturation and Vibrance on a RAW, per colour of the mixer's
// bands (red, orange, yellow, green, aqua, blue, purple, magenta), measured on
// its exports of seven (docs/raw-look.md): [how much colour Saturation +100
// adds, Vibrance's strength in octaves (per unit, per unit squared), how much
// Vibrance darkens]. Its profile makes foliage take nearly twice the colour
// skin does, Vibrance spares skin, and both hold a colour's lightness, but
// for blues, which Vibrance deepens.
const RAW_SATURATION = array<vec4<f32>,8>(
    vec4<f32>(0.99, 0.00, 0.47, 0.01), vec4<f32>(0.88, 0.61, 0.08, 0.03),
    vec4<f32>(1.54, 1.22, 0.14, 0.01), vec4<f32>(1.47, 1.40, 0.15, 0.00),
    vec4<f32>(1.01, 0.83, 0.38, 0.01), vec4<f32>(0.93, 0.91, 0.50, 0.12),
    vec4<f32>(0.56, 0.57, 0.63, 0.14), vec4<f32>(0.87, 0.35, 0.36, 0.02));
// What a colour with no clear hue takes.
const RAW_SATURATION_MUTED = vec4<f32>(1.04, 0.78, 0.62, 0.02);
fn decode_intermediate_soft(v: f32) -> f32 {
    if v <= 0.02740668 { return v / 10.44426855; }
    return exp2(v / 0.07329248 - 7.0) - 0.0075;
}
// What lifting shadows does beyond the lift itself, measured on Resolve's
// exports (a smooth gain alone left photographs flat and grey): it brings
// out local contrast and colour, both in proportion to the lift, and so only
// where the Shadows zone lifts. In Intermediate, per channel:
//   out = in + lift + w * (DETAIL * (luma - blurred luma)
//                          + COLOUR * (1 + DARK * (0.4 - luma)) * (in - luma))
// with luma the Rec.709 luma of the Intermediate values and w the zone's
// lift in Intermediate units over 0.169. Darkening has neither (measured).
const SHADOW_DETAIL: f32 = 0.348;
const SHADOW_COLOUR: f32 = 0.48;
const SHADOW_COLOUR_DARK: f32 = 2.09;
fn log_luma709(rgb: vec3<f32>) -> f32 {
    return dot(vec3<f32>(channel_key(rgb.r), channel_key(rgb.g), channel_key(rgb.b)), vec3<f32>(0.2126, 0.7152, 0.0722));
}
fn shadows_finish(lifted: vec3<f32>, lift: f32, own_luma: f32, detail_base: f32) -> vec3<f32> {
    if lift <= 0.0 { return lifted; }
    let w = lift / 0.169;
    let logged = vec3<f32>(channel_key(lifted.r), channel_key(lifted.g), channel_key(lifted.b));
    let luma = dot(logged, vec3<f32>(0.2126, 0.7152, 0.0722));
    let colour = SHADOW_COLOUR * max(1.0 + SHADOW_COLOUR_DARK * (0.4 - own_luma), 0.0);
    let out = logged + vec3<f32>(w * SHADOW_DETAIL * (own_luma - detail_base)) + w * colour * (logged - vec3<f32>(luma));
    return max(vec3<f32>(decode_intermediate_soft(out.r), decode_intermediate_soft(out.g), decode_intermediate_soft(out.b)), vec3<f32>(0.0));
}
// Highlights has the same kind of finish with its own signs: lifting them
// softens local contrast and colour a little, pulling them brings out a
// little local contrast. w is the zone's offset in Intermediate over 0.2.
fn highlights_finish(rgb: vec3<f32>, offset: f32, own_luma: f32, detail_base: f32) -> vec3<f32> {
    if offset == 0.0 { return rgb; }
    let w = abs(offset) / 0.2;
    var detail = 0.215;
    var colour = -0.045;
    if offset > 0.0 {
        detail = -0.205;
        colour = -0.258;
    }
    let logged = vec3<f32>(channel_key(rgb.r), channel_key(rgb.g), channel_key(rgb.b));
    let luma = dot(logged, vec3<f32>(0.2126, 0.7152, 0.0722));
    let out = logged + vec3<f32>(w * detail * (own_luma - detail_base)) + w * colour * (logged - vec3<f32>(luma));
    return max(vec3<f32>(decode_intermediate_soft(out.r), decode_intermediate_soft(out.g), decode_intermediate_soft(out.b)), vec3<f32>(0.0));
}
fn channel_key(v: f32) -> f32 {
    let y = max(v, 0.0);
    if y <= 0.00262409 { return y * 10.44426855; }
    return (log2(y + 0.0075) + 7.0) * 0.07329248;
}
// The previous engine's controls key off their neighbourhood, and expect it
// to be the picture they are grading. That picture is now the lifted one,
// so its neighbourhood is lifted by the same gain: scene values directly,
// display values through their encoding. Without this, Highlights pulled
// down a lifted pixel by an unlifted key, and the tone response reversed.
fn lifted_neighbourhood(n: vec3<f32>, stops: f32) -> vec3<f32> {
    if stops == 0.0 { return n; }
    let g = exp2(stops);
    if parameters.basic_flags.y == 1u { return n * g; }
    return linear_to_srgb_extended(srgb_to_linear(n) * g);
}

fn basic_v2(rgb: vec3<f32>, tonal: vec3<f32>, structure: vec3<f32>) -> vec3<f32> {
    let gain = parameters.tone.z;
    let display = parameters.domain.x == 1u;
    if parameters.basic_flags.x == 0u && (!display || gain == 1.0) { return rgb * gain; }
    let a = parameters.basic[0];
    let b = parameters.basic[1];
    let raw = parameters.basic_flags.y;
    var c: vec3<f32>;
    if display { c = to_display_domain(rgb) * gain; } else { c = parameters.work_to_output * (rgb * gain); }
    c = apply_filmic_exposure(c, a.x);
    // Shadows, Whites and Blacks are the tone zones now (tone_zones); the
    // previous engine's only supplies Contrast here.
    // Contrast is v3's own now (apply_contrast); none of the previous
    // engine's tonal controls remain here.
    c = apply_tonal_adjustments_v2(c, structure, raw, 0.0, 0.0, 0.0, 0.0, a.z);
    // Highlights is a tone zone now too.
    c = apply_highlights_adjustment_v2(c, tonal, structure, raw, 0.0);
    if display { return from_display_domain(c); }
    // The previous engine's next stage, its HSL panel, runs on every pixel
    // whatever its settings and starts by clipping negative channels, so a
    // colour these controls push out of gamut arrives clipped. Do the same.
    // (In the display domain the return trip clips already.)
    return parameters.srgb_to_work * max(c, vec3<f32>(0.0));
}

// Dehaze's tone and colour, as Lightroom's (measured; dehaze_table.rs).
// Negative: a veil curve on the tonal key, one gain on all channels, then
// colour pulled toward the veil, which takes the photo's haze colour — much
// the same on every photo, the scattering being the detail stage's.
// Positive: the detail stage removes haze where it reads it; this adds the
// tone and colour Lightroom's does beyond that.
fn haze_veil(rgb: vec3<f32>) -> vec3<f32> {
    let amount = parameters.haze.w;
    if amount == 0.0 { return rgb; }
    let a = abs(amount);
    let k = shadow_key(rgb);
    let p = clamp(k, 0.0, 1.0) * 64.0;
    let i = min(u32(floor(p)), 63u);
    let row = mix(parameters.haze_veil[i], parameters.haze_veil[i + 1u], p - f32(i));
    var half = row.x;
    var full = row.y;
    var keep_half = parameters.haze_style.x;
    var keep_full = parameters.haze_style.y;
    if amount > 0.0 {
        half = row.z;
        full = row.w;
        keep_half = parameters.haze_up.x;
        keep_full = parameters.haze_up.y;
    }
    var d: f32;
    var keep: f32;
    if a <= 0.5 {
        d = a * 2.0 * half;
        keep = mix(1.0, keep_half, a * 2.0);
    } else {
        d = mix(half, full, a * 2.0 - 1.0);
        keep = mix(keep_half, keep_full, a * 2.0 - 1.0);
    }
    let from_lin = max(decode_intermediate_soft(k), 0.0);
    let to_lin = max(decode_intermediate_soft(max(k + d, 0.0)), 0.0);
    var gain = 1.0;
    if from_lin > 1e-6 { gain = min(to_lin / from_lin, 64.0); }
    let veiled = rgb * gain + vec3<f32>(max(to_lin - from_lin * gain, 0.0));
    // The veil's colour: the haze colour's, at a fixed brightness.
    var veil_ab = vec2<f32>(0.0);
    let haze = parameters.source_to_work * parameters.haze.xyz;
    let y = dot(max(haze, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    if amount < 0.0 && y > 1e-6 {
        veil_ab = to_lab_work(max(haze, vec3<f32>(0.0)) * (0.5 / y)).yz * parameters.haze_style.z;
    }
    let start = editable(veiled);
    let ab = start.lab.yz * keep + veil_ab * (1.0 - keep);
    return max(finish_edit(start, vec3<f32>(start.lab.x, ab)), vec3<f32>(0.0));
}

fn grade(input:vec3<f32>, tonal:vec3<f32>, structure:vec3<f32>, key:f32, detail_base:f32) -> vec3<f32> {
    if parameters.flags.x == 0u {return input;}
    let balanced=parameters.white_balance*input;
    var toned=balanced;
    var seen=0.0;
    let amounts=zone_amounts();
    if any(amounts != vec4<f32>(0.0)) {
        // As the picture was before the exposure it already has, which is
        // how `key` and the detail base saw it.
        let before=balanced/parameters.tone.y;
        toned=before;
        // The regional key, carried along as each zone moves it.
        var regional=key;
        var parts=vec4<f32>(0.0);
        for (var z=0u; z<4u; z++) {
            let a=amounts[z];
            if a == 0.0 { continue; }
            let own=shadow_key(toned);
            let k=mix(regional, own, parameters.zone_style[0][z]);
            let d=zone_offset(k, z, a);
            parts[z]=d;
            regional=max(regional+d, 0.0);
            // One gain on all channels, taking k to k+d.
            let from_lin=max(decode_intermediate_soft(k),0.0);
            let to_lin=max(decode_intermediate_soft(max(k+d,0.0)),0.0);
            var gain=1.0;
            if from_lin > 1e-6 { gain=min(to_lin/from_lin, 64.0); }
            let together=toned*gain+vec3<f32>(max(to_lin-from_lin*gain,0.0));
            // Each channel on its own, read where the key reads it (shifted
            // by the region's difference from the pixel).
            var each=toned;
            var per_channel=parameters.zone_style[2][z];
            if a > 0.0 { per_channel=parameters.zone_style[1][z]; }
            if per_channel > 0.0 {
                for (var c=0u; c<3u; c++) {
                    let x=channel_key(toned[c]);
                    let dc=zone_offset(x+(k-own), z, a);
                    each[c]=max(decode_intermediate_soft(max(x+dc,0.0)),0.0);
                }
            }
            toned=mix(together, each, per_channel);
        }
        let own_luma=log_luma709(before);
        toned=shadows_finish(toned, parts.y*parameters.zone_style[3][1], own_luma, detail_base);
        toned=highlights_finish(toned, parts.z*parameters.zone_style[3][2], own_luma, detail_base);
        let y0=dot(max(before,vec3<f32>(0.0)),vec3<f32>(0.2126,0.7152,0.0722));
        let y1=dot(max(toned,vec3<f32>(0.0)),vec3<f32>(0.2126,0.7152,0.0722));
        if y0 > 1e-6 && y1 > 1e-6 { seen=log2(clamp(y1/y0, 1e-4, 64.0)); }
        toned*=parameters.tone.y;
    }
    toned=haze_veil(toned);
    // The previous engine's controls see the picture as the zones left it.
    var rgb=basic_v2(toned, lifted_neighbourhood(tonal, seen), lifted_neighbourhood(structure, seen));
    rgb=apply_exposure_shape(rgb, toned);
    rgb=brightness_shown(rgb);
    // After Exposure, as in Lightroom, so the pivot follows the exposed picture.
    rgb=apply_contrast(rgb);
    let y=work_luminance(rgb);
    // DWG's blue coefficient is negative, so a non-physical pixel can land at
    // or below zero luminance. Fade the curve out across the bottom of the
    // floor instead of switching it off at a threshold, which used to put a
    // hard edge between two neighbouring near-black pixels.
    let floor=0.0001;
    let lit=max(y,0.0);
    var scale=1.0;
    // Skipped outright when the curve is neutral: the divide below is not
    // required to return exactly one, and exposure has to stay an exact
    // scaling.
    if parameters.flags.y == 1u {
        var t=max(lit,floor);
        if parameters.curve_flags.y == 1u { t=max(screen_curve(t,0u),0.0); } else { t=tone_curve(t); }
        scale=mix(1.0,t/max(lit,floor),smoothstep(0.0,floor,lit));
    }
    rgb*=scale;
    var graded_y=y*scale;
    if parameters.curve_flags.x == 1u {
        if parameters.curve_flags.y == 1u {
            rgb = vec3<f32>(screen_curve(rgb.r, 1u), screen_curve(rgb.g, 2u), screen_curve(rgb.b, 3u));
        } else {
            rgb = vec3<f32>(channel_curve(rgb.r, 0u), channel_curve(rgb.g, 1u), channel_curve(rgb.b, 2u));
        }
        // The wheels read the same image the ranges select from: after the
        // curves, which move luminance too.
        graded_y = work_luminance(rgb);
    }
    rgb=resolve_saturation(rgb);
    if parameters.flags.z == 0u { return rgb; }
    let as_lightroom=parameters.bands[0].w==1.0;
    if as_lightroom { rgb=mixer_as_lightroom(rgb); }
    let start=editable(rgb);
    var lab=start.lab;
    let chroma=length(lab.yz);
    let angle=atan2(lab.z,lab.y);
    let protect=smoothstep(0.005,0.05,chroma/max(abs(lab.x),0.01));
    // The colour mixer's bands, centred where Lightroom's are (measured on
    // its exports of the chart, mapped to this hue), each colour shared
    // between the two bands either side of it, so a band at its centre acts
    // in full and fades out at its neighbours' centres, as Lightroom's do.
    let centers=array<f32,8>(20.0,42.0,99.0,138.0,166.0,249.0,319.0,345.0);
    var delta=vec3<f32>(0.0);
    var raw_reach=RAW_SATURATION_MUTED;
    let a_deg=degrees(angle);
    for(var i=0u;i<8u;i++) {
        let c0=centers[i];
        let c1=centers[(i+1u)%8u];
        let span=(c1-c0+360.0)%360.0;
        let along=(a_deg-c0+720.0)%360.0;
        if along<span {
            let t=smoothstep(0.0,1.0,along/span);
            if !as_lightroom { delta=parameters.bands[i].xyz*(1.0-t)+parameters.bands[(i+1u)%8u].xyz*t; }
            var reach=RAW_SATURATION;
            raw_reach=mix(raw_reach, mix(reach[i], reach[(i+1u)%8u], t), protect);
        }
    }
    delta*=protect;
    // All ranges sample the same pre-selective color: order-independent edits.
    // Normalize overlaps so adding ranges cannot multiply their strength.
    var custom=vec3<f32>(0.0); var coverage=0.0;
    for(var i=0u;i<8u;i++) {
        let center=parameters.range_center[i];
        let width=parameters.range_width[i];
        let hue_distance=abs(atan2(sin(angle-center.x),cos(angle-center.x)));
        let distance=vec3<f32>(hue_distance,abs(chroma-center.y),abs(lab.x-center.z))/width.xyz;
        let falloff=vec3<f32>(1.0)-smoothstep(vec3<f32>(0.0),vec3<f32>(1.0),distance);
        let w=falloff.x*falloff.y*falloff.z*center.w;
        custom+=parameters.range_adjustment[i].xyz*w; coverage+=w;
    }
    delta+=custom/max(1.0,coverage)*protect;
    let h=angle+parameters.color.z*protect+delta.x;
    // Vibrance, as strong as Lightroom's (measured on its exports by how
    // colourful a pixel already was): muted colours move most. Raising it
    // grows faster toward +100; lowering it fades muted colours nearly to
    // grey at -100 while strong ones keep a quarter of theirs.
    let muted=1.0-smoothstep(0.0,0.4,chroma/max(abs(lab.x),0.01));
    let v=parameters.color.y;
    var vibrance=exp2((0.7*v+0.6*v*v)*muted);
    if v<0.0 {
        vibrance=max(1.0-0.97*pow(-v,0.82)*(1.0-0.52*(1.0-muted)),0.0);
    }
    // Saturation itself is Resolve's now (resolve_saturation, above), but on
    // a RAW shown through a camera profile, where both are Lightroom's.
    var deepen=1.0;
    if parameters.basic_flags.w==1u {
        if v>0.0 {
            vibrance=exp2((raw_reach.y*v+raw_reach.z*v*v)*muted);
            deepen=1.0-raw_reach.w*v*mix(0.5,1.0,v);
        }
        let s=parameters.color.x-1.0;
        vibrance*=max(1.0+s*select(1.0,raw_reach.x,s>0.0),0.0);
    }
    // Saturation and Luminance as strong as Lightroom's: -100 takes a
    // band's colour away entirely, +100 nearly doubles it; darkening goes
    // further than lightening.
    // Measured on photos too: Lightroom moves a muted colour's lightness far
    // less than a vivid one's (skin hardly moves where a red flower does),
    // and takes only part of a muted colour's saturation away. Its hue
    // shift does not depend on it.
    let vivid=pow(min(chroma/0.17,1.0),1.3);
    let sat_reach=0.62+0.3*vivid;
    let room=colour_room(rgb);
    var band_chroma=exp2(delta.y*MIXER_SATURATE*sat_reach*room);
    if delta.y<0.0 { band_chroma=max(1.0+delta.y*sat_reach,0.0); }
    // Darkening eases off toward white too: there the least tint reads as a
    // vivid colour, and pale skies came out in solid patches.
    // And a bright pastel holds a lot of colour as light but looks pale: it is
    // darkened as what it looks like, or lilac ends darker than purple.
    var darkens=vivid;
    if delta.z<0.0 && is_finished() {
        let shown=to_lab_srgb(max(to_display_domain(rgb),vec3<f32>(0.0)));
        darkens=min(vivid,pow(min(length(shown.yz)/0.12,1.0),1.3));
    }
    let band_lightness=select(MIXER_LIGHTEN*vivid,MIXER_DARKEN*room*darkens,delta.z<0.0);
    vibrance=1.0+(vibrance-1.0)*select(1.0,room,vibrance>1.0);
    // The share of a boost made on screen values: a strong blue's, in a
    // finished picture.
    let lighter=exp2(delta.z*band_lightness);
    let more=max(vibrance*band_chroma,1.0);
    let c=chroma*vibrance*band_chroma*pow(more,-start.spent);
    let held=c*mix(1.0,min(lighter,1.0),start.spent);
    let in_lab=lighter*pow(max(lighter,1.0),-start.spent);
    lab=vec3<f32>(lab.x*deepen*in_lab,cos(h)*held,sin(h)*held);
    // Wheels key off the tone-mapped luminance, the same image the custom
    // ranges select from and the one on screen: set exposure and contrast
    // first, then tint the shadows you can actually see.
    // The wheels' tonal ranges and strength, as Lightroom's Color Grading
    // (measured on its exports, by tone): shadows fade gently a long way up,
    // midtones reach well into the brights, highlights build toward white;
    // they overlap rather than share. The output rendering mutes colour in
    // the brightest tones, so the tint is raised there to land as strongly.
    let pos=max(graded_y,0.0);
    let shadow=exp(-pos/0.42);
    let from_mid=log(max(pos,0.0001))-log(0.5);
    let mid=exp(-from_mid*from_mid/select(1.4,1.1,from_mid>0.0));
    let highlight=clamp(pos/1.2,0.0,1.0);
    let bright=1.0+1.3*smoothstep(0.3,1.5,pos);
    // Tinting pure black would colour the parts of the frame that carry no
    // colour, so the chroma terms fade out there. Lightness must not: lifting
    // black off zero is the main thing a shadow wheel is for. The global
    // wheel, like Lightroom's, tints the darkest tones less.
    let tint_gate=smoothstep(0.0,0.02,abs(lab.x));
    let global_gate=smoothstep(0.0,0.6,abs(lab.x))*GRADE_GLOBAL;
    let g=parameters.grading[0]*vec4<f32>(global_gate,global_gate,1.0,1.0)
        +parameters.grading[1]*shadow*GRADE_SHADOWS
        +parameters.grading[2]*mid*GRADE_MIDTONES
        +parameters.grading[3]*highlight*GRADE_HIGHLIGHTS;
    lab+=vec3<f32>(g.z,g.x*tint_gate*bright,g.y*tint_gate*bright);
    let done=finish_edit(start,lab);
    if start.spent == 0.0 { return done; }
    return boost_on_screen(done,pow(more,start.spent),pow(max(lighter,1.0),start.spent));
}
