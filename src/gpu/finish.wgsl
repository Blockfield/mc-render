// Glow, tone and colour of a frame as `develop` in develop.rs makes them, then a sharp change of size
// and the planes of a video: 8-bit 4:2:0 with BT.709 and limited range, chroma sited on the left.
struct Grade {
    shadows: vec3f, saturation: f32,
    lights: vec3f, contrast: f32,
    glow: f32, exposure: f32, corners: f32, grain: f32,
    flare: f32, adapt: f32, frame: u32, pad: u32,
}
struct Params {
    size: vec2u,
    small: vec2u,
    out: vec2u,
    pad: vec2u,
    grade: Grade,
}
// `along` is the step from one point to the next, in points of the row and of the column.
struct Blur { small: vec2u, along: vec2u, radius: u32, pad: u32 }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> light: array<u32>;
@group(0) @binding(2) var<storage, read_write> shrunk: array<vec4f>;

@group(0) @binding(0) var<uniform> blur: Blur;
@group(0) @binding(1) var<storage, read> sharp: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> soft: array<vec4f>;

@group(0) @binding(2) var<storage, read> near_glow: array<vec4f>;
@group(0) @binding(3) var<storage, read> mid_glow: array<vec4f>;
@group(0) @binding(4) var<storage, read> far_glow: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> toned: array<vec4f>;
@group(0) @binding(6) var<storage, read> streaks: array<vec4f>;
@group(0) @binding(7) var<storage, read> adapted: array<f32>;

@group(0) @binding(2) var<storage, read_write> metered: array<f32>;

@group(0) @binding(1) var<storage, read> picture: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> wide: array<vec4f>;

@group(0) @binding(1) var<storage, read> widened: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> planes: array<u32>;

const LIGHTS = 0.7;
const DAZZLES = 6.0;
const USUAL_LIGHT = 0.35;
const ADAPTS_MOST = 1.3;
const METERED = vec2u(32u, 18u);
const STREAK_TINT = vec3f(0.35, 0.6, 1.0);
const LUMA = vec3f(0.2126, 0.7152, 0.0722);
const PI = 3.14159265;
// Lobes of the Lanczos window on each side.
const LOBES = 3.0;

fn half_at(index: u32) -> f32 { return unpack2x16float(light[index / 2u])[index % 2u]; }

fn light_at(at: vec2u) -> vec3f {
    let first = (at.y * params.size.x + at.x) * 3u;
    return vec3f(half_at(first), half_at(first + 1u), half_at(first + 2u));
}

@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= params.small) { return; }
    let end = min(id.xy * 4u + 4u, params.size);
    var sum = vec4f(0.0);
    for (var y = id.y * 4u; y < end.y; y++) {
        for (var x = id.x * 4u; x < end.x; x++) {
            sum += vec4f(min(light_at(vec2u(x, y)), vec3f(40.0)), 1.0);
        }
    }
    shrunk[id.y * params.small.x + id.x] = sum / sum.w;
}

@compute @workgroup_size(8, 8)
fn smear(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= blur.small) { return; }
    let last = vec2i(blur.small) - 1;
    let reach = i32(blur.radius);
    var sum = vec4f(0.0);
    for (var i = -reach; i <= reach; i++) {
        let near = vec2u(clamp(vec2i(id.xy) + vec2i(blur.along) * i, vec2i(0), last));
        sum += sharp[near.y * blur.small.x + near.x];
    }
    soft[id.y * blur.small.x + id.x] = sum / f32(2 * reach + 1);
}

@compute @workgroup_size(1)
fn meter() {
    if params.grade.adapt <= 0.0 {
        metered[0] = 1.0;
        return;
    }
    var stops = 0.0;
    for (var i = 0u; i < METERED.x * METERED.y; i++) {
        let place = (2u * vec2u(i % METERED.x, i / METERED.x) + 1u) * params.small / (2u * METERED);
        stops += log2(clamp(dot(sharp[place.y * params.small.x + place.x].rgb, LUMA), 0.01, 4.0));
    }
    let off = log2(USUAL_LIGHT) - stops / f32(METERED.x * METERED.y);
    metered[0] = exp2(clamp(off * params.grade.adapt, -ADAPTS_MOST, ADAPTS_MOST));
}

@compute @workgroup_size(8, 8)
fn streak(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= blur.small) { return; }
    let reach = i32(blur.radius);
    let first = max(-reach, -i32(id.x));
    let last = min(reach, i32(blur.small.x) - 1 - i32(id.x));
    var sum = 0.0;
    for (var i = first; i <= last; i++) {
        let fade = 1.0 - f32(abs(i)) / f32(reach + 1);
        let near = sharp[id.y * blur.small.x + u32(i32(id.x) + i)].rgb;
        sum += max(dot(near, LUMA) - DAZZLES, 0.0) * fade * fade * fade;
    }
    soft[id.y * blur.small.x + id.x] = vec4f(STREAK_TINT * sum, 1.0);
}

fn glow_at(at: u32) -> vec3f { return (near_glow[at].rgb + mid_glow[at].rgb + far_glow[at].rgb) / 3.0; }

fn curve(x: vec3f) -> vec3f {
    return (x * (0.22 * x + 0.03) + 0.002) / (x * (0.22 * x + 0.3) + 0.06) - 0.002 / 0.06;
}

fn lot(x: u32, y: u32) -> f32 {
    var v = x * 0x9E3779B1u + y * 0x85EBCA77u + params.grade.frame * 0xC2B2AE3Du;
    v = (v ^ (v >> 15u)) * 0x2C1B3C6Du;
    v = (v ^ (v >> 12u)) * 0x297A2D39u;
    v ^= v >> 15u;
    return f32(v >> 8u) / 16777216.0;
}

@compute @workgroup_size(8, 8)
fn tone(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= params.size) { return; }
    let place = clamp((vec2f(id.xy) - 1.5) / 4.0, vec2f(0.0), vec2f(params.small - 1u));
    let low = vec2u(place);
    let high = min(low + 1u, params.small - 1u);
    let part = fract(place);
    let row = params.small.x;
    let above = mix(glow_at(low.y * row + low.x), glow_at(low.y * row + high.x), part.x);
    let below = mix(glow_at(high.y * row + low.x), glow_at(high.y * row + high.x), part.x);
    let grade = params.grade;
    let off = (vec2f(id.xy) + 0.5) / vec2f(params.size) - 0.5;
    let exposure = grade.exposure * adapted[0] * (1.0 - grade.corners * pow(2.0 * dot(off, off), 1.5));
    var streaked = vec3f(0.0);
    if grade.flare > 0.0 {
        let left = mix(streaks[low.y * row + low.x].rgb, streaks[high.y * row + low.x].rgb, part.y);
        let right = mix(streaks[low.y * row + high.x].rgb, streaks[high.y * row + high.x].rgb, part.y);
        streaked = mix(left, right, part.x) * grade.flare;
    }
    let lit = (mix(light_at(id.xy), mix(above, below, part.y), grade.glow) + streaked) * exposure;
    let c = curve(max(lit, vec3f(0.0)) * 2.0) / curve(vec3f(11.2));
    let grey = dot(c, LUMA);
    let vivid = clamp(mix(vec3f(grey), c, grade.saturation), vec3f(0.0), vec3f(1.0));
    let tint = mix(grade.shadows, grade.lights, min(sqrt(max(grey, 0.0)) / LIGHTS, 1.0));
    let v = pow(min(vivid * tint, vec3f(1.0)), vec3f(1.0 / 2.2));
    let deep = mix(v, v * v * (3.0 - 2.0 * v), grade.contrast);
    var grain = 0.0;
    if grade.grain > 0.0 { grain = (lot(id.x, id.y) + lot(id.x + 7919u, id.y) - 1.0) * grade.grain; }
    let shown = deep + grain * (1.0 - deep);
    toned[id.y * params.size.x + id.x] = vec4f(clamp(shown, vec3f(0.0), vec3f(1.0)), 1.0);
}

fn lanczos(x: f32) -> f32 {
    if abs(x) < 1e-4 { return 1.0; }
    if abs(x) >= LOBES { return 0.0; }
    return LOBES * sin(PI * x) * sin(PI * x / LOBES) / (PI * PI * x * x);
}

@compute @workgroup_size(8, 8)
fn widen(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.out.x || id.y >= params.size.y { return; }
    let scale = f32(params.size.x) / f32(params.out.x);
    let spread = max(scale, 1.0);
    let center = (f32(id.x) + 0.5) * scale - 0.5;
    var sum = vec4f(0.0);
    for (var x = i32(ceil(center - LOBES * spread)); x <= i32(floor(center + LOBES * spread)); x++) {
        let near = u32(clamp(x, 0, i32(params.size.x) - 1));
        sum += vec4f(picture[id.y * params.size.x + near].rgb, 1.0) * lanczos((f32(x) - center) / spread);
    }
    wide[id.y * params.out.x + id.x] = sum / sum.w;
}

fn sized(x: u32, y: u32) -> vec3f {
    let scale = f32(params.size.y) / f32(params.out.y);
    let spread = max(scale, 1.0);
    let center = (f32(y) + 0.5) * scale - 0.5;
    var sum = vec4f(0.0);
    for (var k = i32(ceil(center - LOBES * spread)); k <= i32(floor(center + LOBES * spread)); k++) {
        let near = u32(clamp(k, 0, i32(params.size.y) - 1));
        sum += vec4f(widened[near * params.out.x + x].rgb, 1.0) * lanczos((f32(k) - center) / spread);
    }
    return clamp(sum.rgb / sum.w, vec3f(0.0), vec3f(1.0));
}

@compute @workgroup_size(8, 8)
fn bright(@builtin(global_invocation_id) id: vec3u) {
    let x = id.x * 4u;
    if x >= params.out.x || id.y >= params.out.y { return; }
    var four = vec4f(0.0);
    for (var i = 0u; i < 4u; i++) { four[i] = 16.0 + 219.0 * dot(sized(x + i, id.y), LUMA); }
    planes[(id.y * params.out.x + x) / 4u] = pack4xU8(vec4u(four + 0.5));
}

fn chroma(x: u32, y: u32) -> vec2f {
    var c = vec3f(0.0);
    for (var row = y; row < y + 2u; row++) {
        c += 0.25 * sized(max(x, 1u) - 1u, row) + 0.5 * sized(x, row) + 0.25 * sized(x + 1u, row);
    }
    c /= 2.0;
    let grey = dot(c, LUMA);
    return 128.0 + 224.0 * vec2f((c.b - grey) / 1.8556, (c.r - grey) / 1.5748);
}

@compute @workgroup_size(8, 8)
fn colour(@builtin(global_invocation_id) id: vec3u) {
    let x = id.x * 4u;
    let y = id.y * 2u;
    if x >= params.out.x || y >= params.out.y { return; }
    let pair = vec4f(chroma(x, y), chroma(x + 2u, y));
    planes[((params.out.y + id.y) * params.out.x + x) / 4u] = pack4xU8(vec4u(pair + 0.5));
}
