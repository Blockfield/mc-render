enable wgpu_ray_query;

struct Params {
    eye: vec4f,
    right: vec4f,
    up: vec4f,
    forward: vec4f,
    // Direction to the sun and the cosine of its angular radius.
    sun: vec4f,
    sun_color: vec4f,
    zenith: vec4f,
    horizon: vec4f,
    size: vec2u,
    sample: u32,
    bounces: u32,
    lamps: u32,
    haze: f32,
    // Height of the camera's origin over the haze floor.
    floor: f32,
    // The first row of pixels of this pass.
    row: u32,
    // Differs from frame to frame, so that noise does not stick to the glass.
    frame: u32,
    // Lights of this frame alone; they come before the lamps of the world.
    flashes: u32,
    // Rays that only look what stands before a pixel, for every sample; and samples of the whole frame.
    looks: u32,
    samples: u32,
}

struct Surface {
    uv0x: f32, uv0y: f32, uv1x: f32, uv1y: f32, uv2x: f32, uv2y: f32,
    nx: f32, ny: f32, nz: f32,
    texture: u32,
    tr: f32, tg: f32, tb: f32,
    flags: u32,
    emission: f32,
    gloss: f32,
}

struct Image { offset: u32, width: u32, height: u32, pad: u32 }
struct Lamp { center: vec4f, color: vec4f }

struct Pixel {
    // Light that surfaces scatter, divided by their colour, and the first distance.
    lit: vec4f,
    // Light that needs no filter: sky, haze and lamps seen directly; then how many rays
    // albedo and normal are summed over.
    plain: vec4f,
    albedo: vec4f,
    normal: vec4f,
    // The finished light of the pixel, without any filter.
    exact: vec4f,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var world: acceleration_structure;
@group(0) @binding(2) var<storage, read> surfaces: array<Surface>;
@group(0) @binding(3) var<storage, read> images: array<Image>;
@group(0) @binding(4) var<storage, read> texels: array<u32>;
@group(0) @binding(5) var<storage, read> lamps: array<Lamp>;
@group(0) @binding(6) var<storage, read> bases: array<u32>;
@group(0) @binding(7) var<storage, read_write> pixels: array<Pixel>;
@group(0) @binding(8) var<storage, read> moving: array<Surface>;

const GLOWS = 1u;
const GLASS = 2u;
const WATER = 4u;
const LEAF = 8u;
const PUFF = 16u;
const BALL = 32u;
const PI = 3.14159265;
const FAR = 2000.0;
const LAMP_RADIUS = 0.35;
const LAMP_POWER = 5.0;
const GLOW_POWER = 5.0;
const LEAF_THROUGH = 0.35;
// How much more of the light goes on through a puff than turns back.
const PUFF_FORWARD = 0.45;
// Light that a puff sends on many times over reaches farther than one ray would.
const PUFF_SHADE = 0.4;
const HAZE_HEIGHT = 24.0;
const HAZE_REACH = 260.0;
const CANDIDATES = 8u;
// Width of the bell a pixel gathers light with.
const PIXEL_BLUR = 0.4;
// Dimmer lamp light than this is looked at only now and then, and counts for more.
const DIM = 0.15;
// Bounces that always go on; later ones go on the likelier the more light they carry.
const SURE_BOUNCES = 1u;

var<private> state: u32;
var<private> own: u32;

fn random() -> f32 {
    state = state * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32(((word >> 22u) ^ word) >> 8u) / 16777216.0;
}

fn mixed(parts: vec3u) -> u32 {
    var v = parts * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v.x ^ v.z;
}

fn seed(pixel: vec2u) {
    own = mixed(vec3u(pixel, params.frame));
    state = mixed(vec3u(own, params.sample, 1u));
}

// Hashed Owen scrambling (Burley 2020): shuffles the points but keeps them evenly spread.
fn scrambled(value: u32, by: u32) -> u32 {
    var x = reverseBits(value) + by;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return reverseBits(x);
}

// Two numbers that the samples of one pixel share out evenly; `choice` tells decisions apart.
fn spread(choice: u32) -> vec2f { return spread_at(params.sample, choice); }

fn spread_at(sample: u32, choice: u32) -> vec2f {
    let key = mixed(vec3u(own, choice, 7u));
    var index = scrambled(sample, key);
    let first = reverseBits(index);
    var second = 0u;
    for (var v = 0x80000000u; index != 0u; index >>= 1u) {
        if (index & 1u) != 0u { second ^= v; }
        v ^= v >> 1u;
    }
    let both = vec2u(scrambled(first, key * 3u + 1u), scrambled(second, key * 5u + 2u));
    return vec2f(both >> vec2u(8u)) / 16777216.0;
}

const EVEN_BOUNCES = 3u;
const CHOICES = 2u;

// The same for the choices of one bounce; far bounces matter too little for it.
fn draw(bounce: u32, choice: u32) -> vec2f {
    if bounce < EVEN_BOUNCES { return spread(2u + bounce * CHOICES + choice); }
    return vec2f(random(), random());
}

fn basis(n: vec3f) -> mat3x3f {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}

fn cosine(n: vec3f, u: vec2f) -> vec3f {
    let r = sqrt(u.x);
    let a = 2.0 * PI * u.y;
    return normalize(basis(n) * vec3f(r * cos(a), r * sin(a), sqrt(max(0.0, 1.0 - r * r))));
}

fn toward_sun(u: vec2f) -> vec3f {
    let c = mix(1.0, params.sun.w, u.x);
    let r = sqrt(max(0.0, 1.0 - c * c));
    let a = 2.0 * PI * u.y;
    return basis(params.sun.xyz) * vec3f(r * cos(a), r * sin(a), c);
}

fn decode(c: vec3f) -> vec3f { return pow(c, vec3f(2.2)); }

fn index_of(custom: u32, geometry: u32, primitive: u32) -> u32 {
    return bases[custom * 2u + geometry] + primitive;
}

// Surfaces of the frame are numbered after those that stay.
fn surface_at(i: u32) -> Surface {
    let still = arrayLength(&surfaces);
    if i < still { return surfaces[i]; }
    return moving[i - still];
}

fn place_on(s: Surface, bary: vec2f) -> vec2f {
    return vec2f(s.uv0x, s.uv0y) * (1.0 - bary.x - bary.y)
        + vec2f(s.uv1x, s.uv1y) * bary.x + vec2f(s.uv2x, s.uv2y) * bary.y;
}

// Where a ball is met, one point for a whole texel: right, up and toward the eye, 0 to 1.
fn on_ball(s: Surface, bary: vec2f) -> vec3f {
    let image = images[s.texture];
    let size = vec2f(f32(image.width), f32(image.height));
    let uv = (floor(place_on(s, bary) * size) + 0.5) / size;
    let flat_part = vec2f(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y);
    return vec3f(flat_part, sqrt(max(0.0, 1.0 - dot(flat_part, flat_part))));
}

fn ball_normal(s: Surface, on: vec3f) -> vec3f {
    let turn = f32(s.flags >> 16u) / 65536.0 * 2.0 * PI;
    let right = normalize(params.right.xyz);
    let up = normalize(params.up.xyz);
    let across = right * cos(turn) + up * sin(turn);
    let along = up * cos(turn) - right * sin(turn);
    return normalize(across * on.x + along * on.y - params.forward.xyz * on.z + vec3f(0.0, 1e-5, 0.0));
}

fn texel(s: Surface, bary: vec2f) -> vec4f {
    let uv = place_on(s, bary);
    let image = images[s.texture];
    let size = vec2f(f32(image.width), f32(image.height));
    let at = min(vec2u(max(uv, vec2f(0.0)) * size), vec2u(image.width - 1u, image.height - 1u));
    return unpack4x8unorm(texels[image.offset + at.y * image.width + at.x]);
}

struct Hit {
    found: bool,
    t: f32,
    surface: u32,
    bary: vec2f,
}

// How much of a ray a texel stops: glass by chance, so that many rays make it see-through.
fn stops(surface: u32, bary: vec2f, shadow: bool) -> bool {
    let s = surface_at(surface);
    if (s.flags & WATER) != 0u { return !shadow || random() < 0.35; }
    let alpha = texel(s, bary).a;
    if (s.flags & GLASS) != 0u { return random() < alpha; }
    // Fire casts no shadow.
    if (s.flags & PUFF) != 0u {
        var thick = alpha * s.gloss;
        if (s.flags & BALL) != 0u { thick *= min(1.5 * on_ball(s, bary).z, 1.0); }
        if shadow { thick *= PUFF_SHADE * (1.0 - min(s.emission, 1.0)); }
        return random() < thick;
    }
    return alpha > 0.5;
}

fn trace(origin: vec3f, dir: vec3f, far: f32, shadow: bool) -> Hit {
    // Also catches what is not a number, which no query may start with.
    if !(dot(dir, dir) > 0.5 && dot(origin, origin) < 1e12) { return Hit(false, far, 0u, vec2f(0.0)); }
    var query: ray_query;
    let flags = select(0u, 4u, shadow);
    rayQueryInitialize(&query, world, RayDesc(flags, select(0xffu, 1u, shadow), 0.0002, far, origin, dir));
    while rayQueryProceed(&query) {
        let near = rayQueryGetCandidateIntersection(&query);
        if near.kind == RAY_QUERY_INTERSECTION_TRIANGLE {
            let surface = index_of(near.instance_custom_data, near.geometry_index, near.primitive_index);
            if stops(surface, near.barycentrics, shadow) { rayQueryConfirmIntersection(&query); }
        }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    if hit.kind == RAY_QUERY_INTERSECTION_NONE { return Hit(false, far, 0u, vec2f(0.0)); }
    return Hit(true, hit.t, index_of(hit.instance_custom_data, hit.geometry_index, hit.primitive_index), hit.barycentrics);
}

fn blocked(origin: vec3f, dir: vec3f, far: f32) -> bool {
    return trace(origin, dir, far, true).found;
}

fn sky(dir: vec3f, disc: bool) -> vec3f {
    let up = max(dir.y, 0.0);
    var c = mix(params.horizon.rgb, params.zenith.rgb, 1.0 - exp(-3.2 * up));
    let mu = max(dot(dir, params.sun.xyz), 0.0);
    let warm = params.sun_color.rgb;
    c += warm * (0.012 * pow(mu, 8.0) + 0.05 * pow(mu, 96.0)) ;
    if disc && mu > params.sun.w { c += warm * 60.0; }
    return c;
}

// How much of the light from `dir` a surface takes; a cloud takes it from everywhere.
fn falls(n: vec3f, dir: vec3f, cloud: bool) -> f32 {
    return select(max(dot(n, dir), 0.0), 0.5, cloud);
}

// Light of one lamp picked among a few, the brighter and nearer the likelier.
fn lamp_light(p: vec3f, n: vec3f, through: vec3f, cloud: bool, first: u32, count: u32) -> vec3f {
    if count == 0u { return vec3f(0.0); }
    var total = 0.0;
    var picked = 0u;
    var chosen = 0.0;
    for (var i = 0u; i < CANDIDATES; i++) {
        let k = first + min(u32(random() * f32(count)), count - 1u);
        let to = lamps[k].center.xyz - p;
        let d2 = max(dot(to, to), 0.25);
        let w = falls(n, to / sqrt(d2), cloud) * dot(lamps[k].color.rgb, vec3f(0.33)) / d2;
        total += w;
        if w > 0.0 && random() * total < w { picked = k; chosen = w; }
    }
    if chosen <= 0.0 { return vec3f(0.0); }
    let lamp = lamps[picked];
    let spot = lamp.center.xyz + LAMP_RADIUS * normalize(vec3f(random(), random(), random()) * 2.0 - 1.0);
    let to = spot - p;
    let d = length(to);
    let dir = to / d;
    let weight = total / (f32(CANDIDATES) * chosen) * f32(count);
    let light = through * lamp.color.rgb * LAMP_POWER * falls(n, dir, cloud) / max(d * d, 0.25) * weight / PI;
    let look = min(max(light.r, max(light.g, light.b)) / DIM, 1.0);
    if random() >= look { return vec3f(0.0); }
    // The lamp's own block does not shade it.
    if d > 1.0 && blocked(p, dir, d - 0.8) { return vec3f(0.0); }
    return light / look;
}

fn all_lamps(p: vec3f, n: vec3f, through: vec3f, cloud: bool) -> vec3f {
    return lamp_light(p, n, through, cloud, 0u, params.flashes)
        + lamp_light(p, n, through, cloud, params.flashes, params.lamps - params.flashes);
}

// Which way a puff sends light that came along `dir` (Henyey-Greenstein).
fn scattered(dir: vec3f, u: vec2f) -> vec3f {
    let g = PUFF_FORWARD;
    let k = (1.0 - g * g) / (1.0 - g + 2.0 * g * u.x);
    let c = (1.0 + g * g - k * k) / (2.0 * g);
    let r = sqrt(max(0.0, 1.0 - c * c));
    return basis(dir) * vec3f(r * cos(2.0 * PI * u.y), r * sin(2.0 * PI * u.y), c);
}

fn fresnel(cosine_in: f32, f0: f32) -> f32 {
    return f0 + (1.0 - f0) * pow(1.0 - clamp(cosine_in, 0.0, 1.0), 5.0);
}

// The haze between the eye and a hit: what it hides and the light it scatters to the eye.
fn haze(origin: vec3f, dir: vec3f, t: f32) -> vec4f {
    if params.haze <= 0.0 { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let reach = min(t, HAZE_REACH);
    let u = spread(1u);
    let s = reach * u.x;
    let p = origin + dir * s;
    let thick = params.haze * exp(-max(p.y + params.floor, 0.0) / HAZE_HEIGHT);
    let mean = params.haze * exp(-max(origin.y + params.floor + dir.y * reach * 0.5, 0.0) / HAZE_HEIGHT);
    let mu = dot(dir, params.sun.xyz);
    let g = 0.6;
    let phase = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
    var light = mix(params.horizon.rgb, params.zenith.rgb, 0.4);
    if !blocked(p, toward_sun(vec2f(random(), u.y)), FAR) { light += params.sun_color.rgb * phase; }
    return vec4f(light * thick * reach * exp(-thick * s), exp(-mean * reach));
}

// A ray through a pixel, one of those that all samples share out evenly.
fn through_pixel(id: vec2u, sample: u32) -> vec3f {
    let u = spread_at(sample, 0u);
    let jitter = 0.5 + PIXEL_BLUR * sqrt(-2.0 * log(1.0 - u.x)) * vec2f(cos(2.0 * PI * u.y), sin(2.0 * PI * u.y));
    let ndc = (vec2f(id) + jitter) / vec2f(params.size) * 2.0 - 1.0;
    return normalize(params.forward.xyz + ndc.x * params.right.xyz - ndc.y * params.up.xyz);
}

fn ripples(n: vec3f, p: vec3f) -> vec3f {
    let ripple = 0.03 * vec3f(sin(p.x * 3.1 + p.z * 1.7), 0.0, cos(p.z * 2.7 - p.x * 1.3));
    return normalize(n + ripple * abs(n.y));
}

struct Look { albedo: vec3f, normal: vec3f }

// Colour and normal of what a pixel shows, found the way the first bounces of a path find them.
fn look(eye: vec3f, along: vec3f) -> Look {
    var origin = eye;
    var dir = along;
    var through = vec3f(1.0);
    for (var bounce = 0u; bounce <= params.bounces; bounce++) {
        let hit = trace(origin, dir, FAR, false);
        if !hit.found { break; }
        let s = surface_at(hit.surface);
        let geometric = vec3f(s.nx, s.ny, s.nz);
        var n = select(geometric, -geometric, dot(geometric, dir) > 0.0);
        if (s.flags & BALL) != 0u { n = ball_normal(s, on_ball(s, hit.bary)); }
        let albedo = decode(texel(s, hit.bary).rgb) * vec3f(s.tr, s.tg, s.tb);
        let p = origin + dir * hit.t + n * 0.0008;
        if (s.flags & WATER) != 0u {
            let wave = ripples(n, p);
            if random() < fresnel(-dot(dir, wave), 0.02) {
                dir = reflect(dir, wave);
                dir.y = select(dir.y, abs(dir.y), n.y > 0.5);
                origin = p;
            } else {
                through *= mix(vec3f(1.0), albedo, 0.75);
                origin = p - n * 0.0016;
            }
        } else if (s.flags & GLASS) != 0u && random() < fresnel(-dot(dir, n), 0.04) {
            dir = reflect(dir, n);
            origin = p;
        } else {
            return Look(through * max(albedo, vec3f(0.01)), n);
        }
    }
    return Look(vec3f(0.0), vec3f(0.0));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) place: vec3u) {
    let id = vec2u(place.x, place.y + params.row);
    if any(id >= params.size) { return; }
    let at = id.y * params.size.x + id.x;
    seed(id);
    var origin = params.eye.xyz;
    var dir = through_pixel(id, params.sample);

    var out = Pixel(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
    var light = vec3f(0.0);
    var through = vec3f(1.0);
    var seen = false;
    var first_albedo = vec3f(1.0);
    var mirror = true;
    var clear = 1.0;

    for (var bounce = 0u; bounce <= params.bounces; bounce++) {
        let hit = trace(origin, dir, FAR, false);
        if bounce == 0u {
            let air = haze(origin, dir, hit.t);
            out.plain = vec4f(air.rgb, 0.0);
            clear = air.a;
            out.lit.w = hit.t;
        }
        if !hit.found {
            let c = through * sky(dir, mirror);
            if seen { light += c; } else { out.plain += vec4f(c * clear, 0.0); }
            break;
        }
        let s = surface_at(hit.surface);
        let geometric = vec3f(s.nx, s.ny, s.nz);
        let ball = (s.flags & BALL) != 0u;
        var on = vec3f(0.0, 0.0, 1.0);
        var n = select(geometric, -geometric, dot(geometric, dir) > 0.0);
        if ball { on = on_ball(s, hit.bary); n = ball_normal(s, on); }
        let px = texel(s, hit.bary);
        let albedo = decode(px.rgb) * vec3f(s.tr, s.tg, s.tb);
        let p = origin + dir * hit.t + n * 0.0008;

        if (s.flags & WATER) != 0u {
            let wave = ripples(n, p);
            if random() < fresnel(-dot(dir, wave), 0.02) {
                dir = reflect(dir, wave);
                dir.y = select(dir.y, abs(dir.y), n.y > 0.5);
                origin = p;
            } else {
                through *= mix(vec3f(1.0), albedo, 0.75);
                origin = p - n * 0.0016;
            }
            continue;
        }
        if (s.flags & GLASS) != 0u && random() < fresnel(-dot(dir, n), 0.04) {
            dir = reflect(dir, n);
            origin = p;
            continue;
        }

        if (s.flags & GLOWS) != 0u && mirror {
            let peak = max(px.r, max(px.g, px.b));
            let c = through * decode(px.rgb) * GLOW_POWER * s.emission * smoothstep(0.35, 0.9, peak);
            if seen { light += c; } else { out.plain += vec4f(c * clear, 0.0); }
        }

        if !seen {
            seen = true;
            first_albedo = max(albedo, vec3f(0.01));
            out.albedo = vec4f(through * first_albedo, 1.0);
            out.normal = vec4f(n, 1.0);
            through = albedo / first_albedo;
        } else {
            through *= albedo;
        }

        if (s.flags & PUFF) != 0u {
            let inside = origin + dir * hit.t;
            if mirror {
                let c = first_albedo * GLOW_POWER * s.emission * select(1.0, mix(0.45, 1.1, on.z), ball);
                if bounce == 0u { out.plain += vec4f(c * clear, 0.0); } else { light += through * c; }
            }
            let to_sun = toward_sun(draw(bounce, 0u));
            if !blocked(inside, to_sun, FAR) {
                let g = PUFF_FORWARD;
                let bend = 1.0 + g * g - 2.0 * g * dot(dir, to_sun);
                // The side of a ball that looks at the sun is brighter; the mean stays 1.
                let side = select(1.0, 0.4 + 1.6 * max(dot(n, to_sun) + 0.5, 0.0) / 1.5, ball);
                light += side * through * params.sun_color.rgb * (1.0 - g * g) / (4.0 * PI * bend * sqrt(bend));
            }
            light += all_lamps(inside, n, through, true);
            let keep = clamp(max(through.r, max(through.g, through.b)), 0.05, 0.95);
            if bounce >= SURE_BOUNCES {
                if random() > keep { break; }
                through /= keep;
            }
            mirror = false;
            origin = inside;
            dir = scattered(dir, draw(bounce, 1u));
            continue;
        }

        let to_sun = toward_sun(draw(bounce, 0u));
        let facing = dot(n, to_sun);
        let leaf = (s.flags & LEAF) != 0u;
        if facing > 0.0 || leaf {
            let side = select(-n, n, facing > 0.0);
            let share = select(LEAF_THROUGH, 1.0, facing > 0.0);
            if !blocked(p + select(-n * 0.0016, vec3f(0.0), facing > 0.0), to_sun, FAR) {
                var c = params.sun_color.rgb * abs(dot(side, to_sun)) * share / PI;
                if s.gloss > 0.0 {
                    let h = normalize(to_sun - dir);
                    let power = 24.0;
                    c += params.sun_color.rgb * s.gloss * 0.35 * pow(max(dot(n, h), 0.0), power) * max(facing, 0.0);
                }
                light += through * c;
            }
        }
        light += all_lamps(p, n, through, false);

        if bounce >= SURE_BOUNCES {
            let keep = clamp(max(through.r, max(through.g, through.b)), 0.05, 0.95);
            if random() > keep { break; }
            through /= keep;
        }
        mirror = false;
        if s.gloss > 0.0 && random() < s.gloss * 0.25 + fresnel(-dot(dir, n), 0.04) * s.gloss {
            let blur = cosine(n, draw(bounce, 1u));
            dir = normalize(reflect(dir, n) + blur * 0.25);
            origin = p;
            mirror = false;
            continue;
        }
        origin = p;
        if leaf && random() < LEAF_THROUGH {
            origin = p - n * 0.0016;
            dir = cosine(-n, draw(bounce, 1u));
        } else {
            dir = cosine(n, draw(bounce, 1u));
        }
    }
    light = min(light, vec3f(24.0));
    out.lit = vec4f(light * clear, out.lit.w);
    pixels[at].exact += vec4f(out.plain.rgb + out.lit.rgb * out.albedo.rgb, 1.0);
    for (var more = 1u; more <= params.looks; more++) {
        let seen = look(params.eye.xyz, through_pixel(id, params.samples * more + params.sample));
        out.albedo += vec4f(seen.albedo, 0.0);
        out.normal += vec4f(seen.normal, 0.0);
    }
    out.plain.w = f32(1u + params.looks);
    pixels[at].lit += out.lit;
    pixels[at].plain += out.plain;
    pixels[at].albedo += out.albedo;
    pixels[at].normal += out.normal;
}
