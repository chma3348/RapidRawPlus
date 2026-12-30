struct Parameters {
    source_to_work: mat3x3<f32>,
    work_to_output: mat3x3<f32>,
    modes: vec4<u32>,
    flags: vec4<u32>,
    work_to_lms: mat3x3<f32>,
    lms_to_work: mat3x3<f32>,
    white_balance: mat3x3<f32>,
    tone: vec4<f32>,
    color: vec4<f32>,
    bands: array<vec4<f32>,8>,
    grading: array<vec4<f32>,4>,
    curve: array<vec4<f32>,5>,
    range_center: array<vec4<f32>,8>,
    range_width: array<vec4<f32>,8>,
    range_adjustment: array<vec4<f32>,8>,
    frame: vec4<u32>,
    effects: array<vec4<f32>,3>,
    channel_curves: array<vec4<f32>,15>,
    curve_flags: vec4<u32>,
    look: vec4<f32>,
    look_flags: vec4<u32>,
    work_to_look: mat3x3<f32>,
    calibration: array<vec4<f32>,2>,
    srgb_to_work: mat3x3<f32>,
    basic: array<vec4<f32>,2>,
    basic_flags: vec4<u32>,
    agx_to: mat3x3<f32>,
    agx_from: mat3x3<f32>,
    domain: vec4<u32>,
    zone_lift: array<vec4<f32>,65>,
    zone_cut: array<vec4<f32>,65>,
    zone_lift_half: array<vec4<f32>,65>,
    zone_cut_half: array<vec4<f32>,65>,
    contrast: array<vec4<f32>,65>,
    exposure_shape: array<vec4<f32>,65>,
    zone_adapt: array<vec4<f32>,3>,
    zone_style: array<vec4<f32>,4>,
    exposure_colour: vec4<f32>,
    haze_veil: array<vec4<f32>,65>,
    haze: vec4<f32>,
    haze_style: vec4<f32>,
    haze_up: vec4<f32>,
    region: vec4<u32>,
    screen_tones: array<vec4<f32>,65>,
    screen_white: vec4<f32>,
    mixer_light: array<vec4<f32>,65>,
}
@group(0) @binding(0) var<storage, read> source: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> results: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> parameters: Parameters;
// One dummy entry when no captured transform is in use: the layout is fixed.
@group(0) @binding(3) var<storage, read> cube: array<vec4<f32>>;
// A creative LUT, likewise one dummy entry when there is none.
@group(0) @binding(4) var<storage, read> look_table: array<vec4<f32>>;
// Per pixel of this chunk: tonal blur, structure blur. A dummy when unbound.
@group(0) @binding(5) var<storage, read> neighbourhood: array<vec4<f32>>;
// The previous engine's measured Resolve shadow correction, 33^3, red fastest.
@group(0) @binding(6) var<storage, read> shadow_correction_table: array<f32>;

// The captured input transform (sRGB code values to Intermediate) and output
// transform (the reverse), for the display domain. Dummies when unused.
@group(0) @binding(7) var<storage, read> domain_in: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> domain_out: array<vec4<f32>>;

fn domain_in_at(c: vec3<u32>) -> vec3<f32> {
    let size = parameters.domain.y;
    return domain_in[c.x + (c.y + c.z * size) * size].rgb;
}
fn domain_out_at(c: vec3<u32>) -> vec3<f32> {
    let size = parameters.domain.z;
    return domain_out[c.x + (c.y + c.z * size) * size].rgb;
}

/// Working scene values to the linear display values Resolve's rendering
/// gives them.
fn to_display_domain(working: vec3<f32>) -> vec3<f32> {
    let logged = vec3<f32>(encode_intermediate(working.r), encode_intermediate(working.g),
        encode_intermediate(working.b));
    let t = tetra(logged, parameters.domain.z);
    let encoded = domain_out_at(t.corners[0]) * t.weights.x + domain_out_at(t.corners[1]) * t.weights.y
        + domain_out_at(t.corners[2]) * t.weights.z + domain_out_at(t.corners[3]) * t.weights.w;
    return srgb_to_linear(clamp(encoded, vec3<f32>(0.0), vec3<f32>(1.0)));
}

/// And back, through Resolve's input transform, as the picture came in.
fn from_display_domain(display: vec3<f32>) -> vec3<f32> {
    let t = tetra(linear_to_srgb(display), parameters.domain.y);
    let logged = domain_in_at(t.corners[0]) * t.weights.x + domain_in_at(t.corners[1]) * t.weights.y
        + domain_in_at(t.corners[2]) * t.weights.z + domain_in_at(t.corners[3]) * t.weights.w;
    return vec3<f32>(decode_component(logged.r, 2u), decode_component(logged.g, 2u),
        decode_component(logged.b, 2u));
}

// Same table and interpolation as the previous engine's, which samples it
// from a texture; tone_v2.wgsl calls this.
fn resolve_shadow_correction(enc: vec3<f32>) -> f32 {
    let p = clamp(enc, vec3<f32>(0.0), vec3<f32>(1.0)) * 32.0;
    let b = floor(p);
    let f = p - b;
    let i0 = vec3<u32>(b);
    let i1 = min(i0 + vec3<u32>(1u), vec3<u32>(32u));
    let c000 = shadow_correction_table[(i0.z * 33u + i0.y) * 33u + i0.x];
    let c100 = shadow_correction_table[(i0.z * 33u + i0.y) * 33u + i1.x];
    let c010 = shadow_correction_table[(i0.z * 33u + i1.y) * 33u + i0.x];
    let c110 = shadow_correction_table[(i0.z * 33u + i1.y) * 33u + i1.x];
    let c001 = shadow_correction_table[(i1.z * 33u + i0.y) * 33u + i0.x];
    let c101 = shadow_correction_table[(i1.z * 33u + i0.y) * 33u + i1.x];
    let c011 = shadow_correction_table[(i1.z * 33u + i1.y) * 33u + i0.x];
    let c111 = shadow_correction_table[(i1.z * 33u + i1.y) * 33u + i1.x];
    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= parameters.modes.z { return; }
    let pixel = source[id.x];
    let linear = vec3<f32>(decode_component(pixel.r, parameters.modes.x),
        decode_component(pixel.g, parameters.modes.x), decode_component(pixel.b, parameters.modes.x));
    let working = parameters.source_to_work * linear;
    // Where this pixel is: the pass walks the image as a flat list.
    let index = parameters.frame.z + id.x;
    let width = max(parameters.frame.x, 1u);
    var position = vec2<f32>(f32(index % width), f32(index / width)) + vec2<f32>(0.5);
    var dims = vec2<f32>(f32(width), f32(max(parameters.frame.y, 1u)));
    // Part of a larger picture: where it sits in the whole, so the vignette
    // and grain land where they would on the whole picture.
    if parameters.region.z > 0u {
        position += vec2<f32>(f32(parameters.region.x), f32(parameters.region.y));
        dims = vec2<f32>(f32(parameters.region.z), f32(max(parameters.region.w, 1u)));
    }
    // The unedited neighbourhood the Basic tone controls read; without one
    // bound they see the pixel itself, in the encoding they expect.
    var tonal: vec3<f32>;
    var structure: vec3<f32>;
    // The tone zones read an edge-aware regional key and the detail base,
    // packed in the structure entry's fourth component; without a
    // neighbourhood, the pixel's own (and so no detail term).
    var key: f32;
    var detail_base: f32;
    if parameters.basic_flags.z == 1u {
        // The bound neighbourhood starts at pixel `frame.w`: the whole
        // picture's when it stays on the GPU between passes, this chunk's
        // otherwise.
        let at = (parameters.frame.z + id.x - parameters.frame.w) * 2u;
        tonal = neighbourhood[at].rgb;
        structure = neighbourhood[at + 1u].rgb;
        let packed = unpack2x16float(bitcast<u32>(neighbourhood[at + 1u].w));
        key = packed.x;
        detail_base = packed.y;
    } else {
        var own = max(parameters.work_to_output * working, vec3<f32>(0.0));
        if parameters.domain.x == 1u { own = to_display_domain(working); }
        tonal = select(linear_to_srgb_extended(own), own, parameters.basic_flags.y == 1u);
        structure = tonal;
        key = shadow_key(working);
        detail_base = log_luma709(working);
    }
    let graded = film_saturation(vignette(grade(centre(calibrate(working), position, dims), tonal, structure, key, detail_base), position, dims));
    // A captured transform replaces the whole rendering step, encode included,
    // and reads working values directly: its domain is the working space.
    let scene = look_scene(graded);
    var encoded: vec3<f32>;
    if parameters.modes.y == 6u {
        encoded = render_captured(scene);
    } else if parameters.modes.y >= 7u {
        // The previous engine rendered a rendered picture from its display
        // values, so it is handed those here too.
        var linear = parameters.work_to_output * scene;
        if parameters.domain.x == 1u { linear = to_display_domain(scene); }
        encoded = render_previous(linear, parameters.modes.y);
    } else {
        let display = render_output(parameters.work_to_output * scene, parameters.modes.y);
        encoded = vec3<f32>(encode_srgb(display.r), encode_srgb(display.g), encode_srgb(display.b));
    }
    encoded = look_display(encoded, graded);
    encoded = film_grain(encoded, position, dims);
    if parameters.modes.w == 1u {
        results[id.x*3u] = vec4<f32>(working, pixel.a);
        results[id.x*3u+1u] = vec4<f32>(graded, pixel.a);
        results[id.x*3u+2u] = vec4<f32>(encoded, pixel.a);
    } else if parameters.modes.w == 2u {
        // Graded only: what a local adjustment consumes, at a third of the
        // readback of a full capture.
        results[id.x] = vec4<f32>(graded, pixel.a);
    } else {
        results[id.x] = vec4<f32>(encoded, pixel.a);
    }
}

// The previous engine's tone mappers, on linear sRGB, after its gamut
// safety step; each returns display-encoded sRGB. Its Basic mapper had a RAW
// path and a display path, chosen here as there by the kind of source.
fn render_previous(linear: vec3<f32>, mode: u32) -> vec3<f32> {
    let c = compress_gamut_soft(linear);
    var out: vec3<f32>;
    if mode == 9u {
        out = linear_to_srgb(tonemap_filmic(c));
    } else if mode == 8u {
        out = agx_full_transform_with(c, parameters.agx_to, parameters.agx_from);
    } else if parameters.basic_flags.y == 1u {
        out = basic_raw_rendering(c);
    } else {
        out = linear_to_srgb(c);
    }
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Vignette as exposure in the working space, so a lightened corner rolls off
// through the output transform like any other bright value. The shape is
// the previous engine's: a radial profile normalised so the extreme corner
// is exactly one, beginning at the midpoint and softened by the feather.
fn vignette(rgb: vec3<f32>, position: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let v = parameters.effects[0];
    if v.x == 0.0 { return rgb; }
    let uv = (position / dims - vec2<f32>(0.5)) * 2.0;
    let aspect = dims.y / dims.x;
    var reach: f32;
    if parameters.effects[2].z == 0.0 {
        // As saved before Roundness was a shape.
        let shaped = sign(uv) * pow(abs(uv), vec2<f32>(1.0 - v.z));
        reach = length(shaped * vec2<f32>(1.0, aspect)) / max(length(vec2<f32>(1.0, aspect)), 1e-4);
    } else if v.z < 0.0 {
        // Toward the frame's own shape: a rectangle with rounded corners.
        let p = 2.0 - 6.0 * v.z;
        let tall = mix(aspect, 1.0, -v.z);
        reach = pow((pow(abs(uv.x), p) + pow(abs(uv.y) * tall, p)) / (1.0 + pow(tall, p)), 1.0 / p);
    } else {
        // Toward a circle that touches the frame's far sides.
        let corner = length(vec2<f32>(1.0, aspect));
        reach = length(uv * vec2<f32>(1.0, aspect)) / max(mix(corner, max(1.0, aspect), v.z), 1e-4);
    }
    let start = v.y * 0.6;
    // Lightroom's darkening reaches a little further into the frame than
    // the previous engine's shape; its lightening does not.
    let power = select(1.0, VIGNETTE_DARKEN_POWER, v.x < 0.0);
    let falloff = pow(clamp((reach - start) / max(1.0 - start, 1e-4), 0.0, 1.0), power * (1.0 + v.w * 2.0));
    // As strong as Lightroom's (measured on its exports, in stops on the
    // midtones near the corners): darkening in proportion to the amount;
    // lightening as far on the midtones, but still as exposure — its own
    // lift washes the shadows toward white, which this deliberately does not.
    var stops = v.x * (VIGNETTE_DARKEN + VIGNETTE_DARKEN_BEND * abs(v.x));
    if v.x > 0.0 {
        stops = v.x * (VIGNETTE_LIFT + VIGNETTE_LIFT_BEND * v.x);
    }
    return rgb * exp2(stops * falloff);
}

const VIGNETTE_DARKEN: f32 = 4.88;
const VIGNETTE_DARKEN_BEND: f32 = 1.34;
const VIGNETTE_LIFT: f32 = 5.6;
const VIGNETTE_LIFT_BEND: f32 = 0.6;
const VIGNETTE_DARKEN_POWER: f32 = 0.9;

// The previous engine's camera calibration, in the linear
// sRGB primaries it was defined in: a hue matrix that leans each primary
// toward its neighbours, saturation weighted by how much of each primary a
// colour holds, and a green-magenta tint that fades out above the shadows.
fn calibrate(working: vec3<f32>) -> vec3<f32> {
    let a = parameters.calibration[0];
    let b = parameters.calibration[1];
    if b.w == 0.0 { return working; }
    let h_r = a.y;
    let h_g = a.w;
    let h_b = b.y;
    let hue = mat3x3<f32>(
        vec3<f32>(1.0 - abs(h_r), max(0.0, h_r), max(0.0, -h_r)),
        vec3<f32>(max(0.0, -h_g), 1.0 - abs(h_g), max(0.0, h_g)),
        vec3<f32>(max(0.0, h_b), max(0.0, -h_b), 1.0 - abs(h_b)));
    // Normalised so each row sums to one: the previous engine's matrix
    // moved the primary but also tinted neutrals (a red hue shift turned
    // grey green); here white stays white and the primary still moves.
    let rows = hue * vec3<f32>(1.0);
    var c = (hue * (parameters.work_to_output * working)) / rows;
    let weights = vec3<f32>(0.2126, 0.7152, 0.0722);
    let luma = dot(max(c, vec3<f32>(0.0)), weights);
    let sum = c.r + c.g + c.b;
    var share = vec3<f32>(0.0);
    if sum > 0.001 { share = c / sum; }
    let boost = dot(share, vec3<f32>(a.z, b.x, b.z));
    c += (c - vec3<f32>(luma)) * boost * select(1.0, colour_room(working), boost > 0.0);
    if abs(a.x) > 0.001 {
        let shadow = 1.0 - smoothstep(0.0, 0.3, dot(max(c, vec3<f32>(0.0)), weights));
        let tint = vec3<f32>(1.0 + a.x * 0.25, 1.0 - a.x * 0.25, 1.0 + a.x * 0.25);
        c = mix(c, c * tint, shadow);
    }
    return parameters.srgb_to_work * c;
}

// The previous engine's Centre, pointwise half: a radial weight that is one
// in the middle and falls to zero past the frame's edge, as there. The
// middle gains up to a fifth of a stop and chroma; the edges lose chroma.
// (Its other half, local contrast, runs with detail on the CPU.)
fn centre_weight(position: vec2<f32>, dims: vec2<f32>) -> f32 {
    let aspect = dims.y / dims.x;
    let uv = (position / dims - vec2<f32>(0.5)) * 2.0;
    let d = length(uv * vec2<f32>(1.0, aspect)) * 0.5;
    return 1.0 - smoothstep(0.4 - 0.375, 0.4 + 0.375, d);
}

fn centre(rgb: vec3<f32>, position: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let c = parameters.effects[2].x;
    if c == 0.0 { return rgb; }
    let m = centre_weight(position, dims);
    let lifted = rgb * exp2(m * c * 0.5);
    let chroma = max(1.0 + m * c * 0.7 - (1.0 - m) * c * 0.8, 0.0);
    let start = editable(lifted);
    return finish_edit(start, vec3<f32>(start.lab.x, start.lab.yz * chroma));
}

// Film saturation, as the previous engine had it: chroma eased toward
// neutral in deep shadows and near white, in Oklab so hue never moves.
fn film_saturation(rgb: vec3<f32>) -> vec3<f32> {
    let amount = parameters.effects[2].y;
    if amount <= 0.001 { return rgb; }
    let start = editable(rgb);
    let lab = start.lab;
    let l = clamp(lab.x, 0.0, 1.2);
    let highlight = smoothstep(0.78, 1.05, l);
    let shadow = 1.0 - smoothstep(0.05, 0.28, l);
    let desat = clamp((highlight * 0.75 + shadow * 0.55) * amount, 0.0, 0.9);
    return finish_edit(start, vec3<f32>(lab.x, lab.yz * (1.0 - desat)));
}

fn grain_hash(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn grain_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let g = array<vec2<f32>, 4>(
        vec2<f32>(grain_hash(i), grain_hash(i + vec2<f32>(11.0, 37.0))) * 2.0 - 1.0,
        vec2<f32>(grain_hash(i + vec2<f32>(1.0, 0.0)), grain_hash(i + vec2<f32>(12.0, 37.0))) * 2.0 - 1.0,
        vec2<f32>(grain_hash(i + vec2<f32>(0.0, 1.0)), grain_hash(i + vec2<f32>(11.0, 38.0))) * 2.0 - 1.0,
        vec2<f32>(grain_hash(i + vec2<f32>(1.0, 1.0)), grain_hash(i + vec2<f32>(12.0, 38.0))) * 2.0 - 1.0);
    let bottom = mix(dot(g[0], f), dot(g[1], f - vec2<f32>(1.0, 0.0)), u.x);
    let top = mix(dot(g[2], f - vec2<f32>(0.0, 1.0)), dot(g[3], f - vec2<f32>(1.0, 1.0)), u.x);
    return mix(bottom, top, u.y);
}

// Grain's measured model (see film_grain): the noise lattice's spacing as a
// fraction of the short edge at Size 25, and the strength numerator (encoded
// units at Amount 100), calibrated so the grain's size and per-pixel
// strength match Lightroom's at full resolution.
const GRAIN_CELL: f32 = 0.00054;
const GRAIN_STRENGTH: f32 = 35.2;
// Size, measured against Lightroom's Size 50 (its default is 25): its grain
// grows far less than in proportion, and gets stronger as it grows.
const GRAIN_SIZE_POWER: f32 = 0.7;
const GRAIN_SIZE_STRENGTH: f32 = 0.18;

// Grain on the finished, display-encoded image, as Lightroom's is, measured
// on its exports (tools/adobe_detail.py): sized relative to the photograph,
// like film — a grain about 0.1% of the short edge across at Size 25 — and
// as strong per pixel as 424 / sqrt(short edge) L* at Amount 100, so a small
// photo's grain is coarser and stronger than a large one's. Nearly even
// across tones (an eighth lighter in the brightest), and colourless: on a
// grey sky Lightroom's grain changes colour by a tenth of a unit. The field
// lives in full-resolution
// coordinates; a smaller preview shows it averaged, as Lightroom's does.
fn film_grain(encoded: vec3<f32>, position: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let g = parameters.effects[1];
    if g.x <= 0.0 { return encoded; }
    let scale = max(g.w, 1e-4);
    let short_full = min(dims.x, dims.y) / scale * parameters.effects[2].w;
    // Cell size in full-resolution pixels, and on screen.
    let cell = max(GRAIN_CELL * short_full * pow(max(g.y, 0.0), GRAIN_SIZE_POWER), 0.25);
    let cell_here = cell * scale;
    let shown = max(cell_here, 1.0);
    // A preview smaller than the photograph shows the grain averaged, as
    // Lightroom's full-size grain is when shrunk (measured: about 0.6 of
    // its per-pixel strength at 0.43 of the size, i.e. scale^0.62).
    let averaged = pow(min(scale, 1.0), 0.62);
    let coord = position / shown;
    let strength = g.x * GRAIN_STRENGTH / sqrt(short_full) * averaged
        * pow(max(g.y, 1e-3), GRAIN_SIZE_STRENGTH);
    let luma = max(dot(encoded, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
    let tones = smoothstep(0.0, 0.03, luma) * (1.0 - 0.12 * smoothstep(0.75, 1.0, luma));
    let fine = grain_noise(coord);
    let rough = grain_noise(coord * 0.6 + vec2<f32>(5.2, 1.3));
    let n = mix(fine, rough, g.z);
    return encoded + vec3<f32>(n * strength * tones);
}

