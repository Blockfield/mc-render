enable wgpu_ray_query;

// Without effects the card gets a program that has none of them.
override EFFECTS: bool = true;

struct Params {
    eye: vec4f,
    right: vec4f,
    up: vec4f,
    forward: vec4f,
    // Direction to the sun and the cosine of its angular radius.
    sun: vec4f,
    sun_color: vec4f,
    // Colour of the sky above, and how much it rains.
    zenith: vec4f,
    horizon: vec4f,
    // How wet and how white open ground is, and where the pattern of puddles starts.
    weather: vec4f,
    size: vec2u,
    // The first sample of this pass, and one after the last.
    first: u32,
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
    end: u32,
    // The second of the clip.
    second: f32,
    // How much a lightning lights the sky now, and how much of the sky clouds cover.
    flash: f32,
    cover: f32,
    // Radius of the opening of the lens, and how far ahead things are sharp.
    lens: f32,
    focus: f32,
    // How strongly the texels of a face stand out of it.
    relief: f32,
    // How much smooth faces mirror, how dark it is where things meet, and how strong shafts of light are.
    shine: f32,
    contact: f32,
    shafts: f32,
    pad: vec2f,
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

// Bits of things by the rays that meet them, see `Gpu`.
const SHADES = 1u;
const SEEN = 2u;
const GLOWS = 1u;
const GLASS = 2u;
const WATER = 4u;
const LEAF = 8u;
const PUFF = 16u;
const BALL = 32u;
const OPEN = 64u;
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
// So many lamps are all looked at to pick one; of more, a few drawn by lot are.
const ALL_LAMPS = 16u;
const CANDIDATES = 4u;
// Width of the bell a pixel gathers light with.
const PIXEL_BLUR = 0.4;
// Dimmer lamp light than this is looked at only now and then, and counts for more.
const DIM = 0.15;
// Bounces that always go on; later ones go on the likelier the more light they carry.
const SURE_BOUNCES = 1u;
// The first of the numbers of `spread` for layers that rays from the eye go through.
const LAYERS = 64u;
// Colour of the sky in a lightning.
const FLASH = vec3f(1.5, 1.75, 2.3);
// How high over the ground soft clouds begin, how deep they are and how wide one is, in blocks, and their way a second.
const CLOUDS_LOW = 130.0;
const CLOUDS_DEEP = 60.0;
const CLOUDS_WIDE = 150.0;
const CLOUDS_DRIFT = vec2f(2.5, 1.1);
const CLOUD_STEPS = 8u;

var<private> state: u32;
var<private> own: u32;
var<private> sample: u32;
// The first of the numbers that belong to this pixel in the sequence of the whole frame.
var<private> line: u32;
// Whether the ray in flight comes straight from the eye.
var<private> from_eye: bool;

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

fn seed(number: u32) {
    sample = number;
    state = mixed(vec3u(own, number, 1u));
}

// Hashed Owen scrambling (Burley 2020): shuffles the points but keeps them evenly spread.
// Takes the bits of the value from the last to the first.
fn scrambled(reversed: u32, by: u32) -> u32 {
    var x = reversed + by;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return reverseBits(x);
}

// The second number of the Sobol sequence, bits from the last to the first.
fn second_of(index: u32) -> u32 {
    var x = index;
    x ^= (x >> 16u) & 0x0000ffffu;
    x ^= (x >> 8u) & 0x00ff00ffu;
    x ^= (x >> 4u) & 0x0f0f0f0fu;
    x ^= (x >> 2u) & 0x33333333u;
    x ^= (x >> 1u) & 0x55555555u;
    return x;
}

// Bits of a number with room for another bit after each.
fn apart(v: u32) -> u32 {
    var x = v & 0xffffu;
    x = (x | (x << 8u)) & 0x00ff00ffu;
    x = (x | (x << 4u)) & 0x0f0f0f0fu;
    x = (x | (x << 2u)) & 0x33333333u;
    return (x | (x << 1u)) & 0x55555555u;
}

// One sequence goes through the pixels along a Z curve, so near pixels share it out among them too:
// what noise is left differs from each pixel to the next, which a filter removes best (Ahmed and Wonka 2020).
fn begin(id: vec2u) {
    let samples = params.samples * (1u + params.looks);
    own = mixed(vec3u(id, params.frame));
    line = (apart(id.x) | (apart(id.y) << 1u)) << (32u - countLeadingZeros(samples - 1u));
}

// Two numbers that the samples of one pixel share out evenly; `choice` tells decisions apart.
fn spread(choice: u32) -> vec2f { return spread_at(sample, choice); }

fn spread_at(number: u32, choice: u32) -> vec2f {
    let key = mixed(vec3u(params.frame, choice, 7u));
    let index = scrambled(reverseBits(line + number), key);
    let both = vec2u(scrambled(index, key * 3u + 1u), scrambled(second_of(index), key * 5u + 2u));
    return vec2f(both >> vec2u(8u)) / 16777216.0;
}

const EVEN_BOUNCES = 3u;
const CHOICES = 2u;
// Where on the lens a ray starts.
const OPENING = 11u;

// The same for the choices of one bounce; far bounces matter too little for it.
fn draw(bounce: u32, choice: u32) -> vec2f {
    if bounce < EVEN_BOUNCES { return spread(2u + bounce * CHOICES + choice); }
    return vec2f(random(), random());
}

// Choices between two ways.
const REFLECTS = 8u;
const SHINES = 9u;
const PASSES = 10u;

// A number for such a choice, shared out evenly at the first surface.
fn lot(bounce: u32, choice: u32) -> f32 {
    if bounce == 0u { return spread(choice).x; }
    return random();
}

// The same for two numbers that pick a lamp of a group, and for two that pick a place on it.
fn lamp_draw(bounce: u32, choice: u32) -> vec2f {
    if bounce < EVEN_BOUNCES { return spread(16u + bounce * 4u + choice); }
    return vec2f(random(), random());
}

// A number for the chance that a layer stops a ray. All rays from the eye through one pixel meet the same few layers,
// so each layer has a sequence of its own for them; both halves of a face share it.
fn layer_draw(surface: u32) -> f32 {
    if from_eye { return spread(LAYERS + (surface >> 1u)).x; }
    return random();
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
    // Fire casts no shadow. Most rays go through a thin puff wherever they meet it, so its picture is looked at last.
    if (s.flags & PUFF) != 0u {
        var thick = s.gloss;
        if shadow { thick *= PUFF_SHADE * (1.0 - min(s.emission, 1.0)); }
        let u = layer_draw(surface);
        if u >= thick { return false; }
        thick *= texel(s, bary).a;
        if (s.flags & BALL) != 0u { thick *= min(1.5 * on_ball(s, bary).z, 1.0); }
        return u < thick;
    }
    let alpha = texel(s, bary).a;
    if (s.flags & GLASS) != 0u { return layer_draw(surface) < alpha; }
    return alpha > 0.5;
}

fn trace(origin: vec3f, dir: vec3f, far: f32, shadow: bool) -> Hit {
    // Also catches what is not a number, which no query may start with.
    if !(dot(dir, dir) > 0.5 && dot(origin, origin) < 1e12) { return Hit(false, far, 0u, vec2f(0.0)); }
    var query: ray_query;
    let flags = select(0u, 4u, shadow);
    rayQueryInitialize(&query, world, RayDesc(flags, select(SEEN, SHADES, shadow), 0.0002, far, origin, dir));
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

fn sky(dir: vec3f, disc: bool) -> vec3f {
    let up = max(dir.y, 0.0);
    var c = mix(params.horizon.rgb, params.zenith.rgb, 1.0 - exp(-3.2 * up));
    let mu = max(dot(dir, params.sun.xyz), 0.0);
    let warm = params.sun_color.rgb;
    c += warm * (0.012 * pow(mu, 8.0) + 0.05 * pow(mu, 96.0)) ;
    if disc && mu > params.sun.w { c += warm * 60.0; }
    c += params.flash * FLASH * 0.2;
    if params.cover <= 0.0 || dir.y <= 0.0 { return c; }
    if disc { return clouded(dir, c); }
    let lit = 0.6 * mix(params.horizon.rgb, params.zenith.rgb, 0.4) + 0.05 * warm + params.flash * FLASH;
    return mix(c, lit, 0.8 * params.cover * smoothstep(0.0, 0.3, dir.y));
}

fn chance(cell: vec2f) -> f32 {
    return f32(mixed(vec3u(vec2u(vec2i(cell) + 65536), 77u)) >> 8u) / 16777216.0;
}

fn patches(at: vec2f) -> f32 {
    let cell = floor(at);
    let part = at - cell;
    let soft = part * part * (3.0 - 2.0 * part);
    let near = mix(chance(cell), chance(cell + vec2f(1.0, 0.0)), soft.x);
    let far = mix(chance(cell + vec2f(0.0, 1.0)), chance(cell + vec2f(1.0, 1.0)), soft.x);
    return mix(near, far, soft.y);
}

fn billows(at: vec2f, octaves: u32) -> f32 {
    var place = at;
    var sum = 0.0;
    var share = 0.5;
    for (var i = 0u; i < octaves; i++) {
        sum += share * patches(place);
        place = mat2x2f(1.6, 1.2, -1.2, 1.6) * place + 19.7;
        share *= 0.5;
    }
    return sum / (1.0 - share * 2.0);
}

// Soft clouds before the sky behind them: a few steps through a layer that the sun shines into.
fn clouded(dir: vec3f, behind: vec3f) -> vec3f {
    let low = CLOUDS_LOW / dir.y;
    let start = (params.eye.xz + params.weather.zw + params.second * CLOUDS_DRIFT + dir.xz * low) / CLOUDS_WIDE;
    let through = dir.xz / max(dir.y, 0.12) * CLOUDS_DEEP / CLOUDS_WIDE;
    let edge = mix(0.74, 0.22, params.cover);
    let mu = max(dot(dir, params.sun.xyz), 0.0);
    let shade = mix(params.horizon.rgb, params.zenith.rgb, 0.45);
    let sun = params.sun_color.rgb * (0.10 + 0.25 * pow(mu, 12.0));
    var clear = 1.0;
    var light = vec3f(0.0);
    for (var i = 0u; i < CLOUD_STEPS; i++) {
        let high = (f32(i) + 0.5) / f32(CLOUD_STEPS);
        let at = start + through * high;
        let thick = smoothstep(edge, edge + 0.28, billows(at, 5u) - 0.30 * abs(high - 0.3));
        if thick <= 0.0 { continue; }
        let toward = smoothstep(edge - 0.05, edge + 0.4, billows(at + params.sun.xz * 0.22, 3u));
        let heavy = smoothstep(0.3, 0.72, billows(at * 0.6 + 7.0, 3u));
        let c = shade * mix(0.42, 1.0, high) * mix(1.15, mix(0.62, 0.34, params.cover), heavy * thick) + sun * exp(-2.2 * toward * (1.2 - high))
            + params.flash * FLASH * 0.5 * (1.5 - high) * mix(1.2, 0.2, heavy);
        let stops = 1.0 - exp(-1.1 * thick);
        light += clear * stops * c;
        clear *= 1.0 - stops;
        if clear < 0.03 { break; }
    }
    let near = exp(-low / 2600.0) * smoothstep(0.0, 0.06, dir.y);
    return mix(behind, light + behind * clear, near);
}

// How much of the light from `dir` a surface takes; a cloud takes it from everywhere.
fn falls(n: vec3f, dir: vec3f, cloud: bool) -> f32 {
    return select(max(dot(n, dir), 0.0), 0.5, cloud);
}

// Light on its way to a surface, and the ray that may find it hidden; none is needed where `far` is 0.
struct Beam { start: vec3f, far: f32, dir: vec3f, light: vec3f }

const DARK = Beam(vec3f(0.0), 0.0, vec3f(0.0), vec3f(0.0));

fn strength(light: vec3f) -> f32 { return max(light.r, max(light.g, light.b)); }

// Light of one lamp of a group picked by one number, the brighter and nearer the likelier.
fn lamp_beam(p: vec3f, n: vec3f, through: vec3f, cloud: bool, bounce: u32, group: u32) -> Beam {
    let first = select(params.flashes, 0u, group == 0u);
    let count = select(params.lamps - params.flashes, params.flashes, group == 0u);
    if count == 0u { return DARK; }
    let u = lamp_draw(bounce, group * 2u);
    let all = count <= ALL_LAMPS;
    let looked = select(CANDIDATES, count, all);
    var rest = u.x;
    var total = 0.0;
    var picked = 0u;
    var chosen = 0.0;
    for (var i = 0u; i < looked; i++) {
        var k = first + i;
        if !all { k = first + min(u32((f32(i) + random()) / f32(looked) * f32(count)), count - 1u); }
        let to = lamps[k].center.xyz - p;
        let d2 = max(dot(to, to), 0.25);
        let w = falls(n, to / sqrt(d2), cloud) * dot(lamps[k].color.rgb, vec3f(0.33)) / d2;
        if w <= 0.0 { continue; }
        total += w;
        let part = w / total;
        // What is left of the number after a choice is as even as it was, so it serves for the next one.
        if rest < part {
            picked = k;
            chosen = w;
            rest /= part;
        } else {
            rest = min((rest - part) / (1.0 - part), 0.9999999);
        }
    }
    if chosen <= 0.0 { return DARK; }
    let lamp = lamps[picked];
    let spot = lamp.center.xyz
        + LAMP_RADIUS * normalize(vec3f(u.y, lamp_draw(bounce, group * 2u + 1u)) * 2.0 - 1.0);
    let to = spot - p;
    let d = length(to);
    let dir = to / d;
    let weight = total / chosen * f32(count) / f32(looked);
    let light = through * lamp.color.rgb * LAMP_POWER * falls(n, dir, cloud) / max(d * d, 0.25) * weight / PI;
    // The lamp's own block does not shade it.
    return Beam(p, select(0.0, d - 0.8, d > 1.0), dir, light);
}

// Light of a beam that nothing hides; dim ones are looked at only now and then, and count for more.
fn arrives(beam: Beam) -> vec3f {
    let look = min(strength(beam.light) / DIM, 1.0);
    if random() >= look { return vec3f(0.0); }
    if beam.far > 0.0 && trace(beam.start, beam.dir, beam.far, true).found { return vec3f(0.0); }
    return beam.light / look;
}

// Light that comes straight from the sun, from a flash or from a lamp: one ray goes to one of them, the brighter the likelier.
// At the first surface the sun has a ray of its own, or a sun that is hidden would leave few rays for fires and lamps.
fn direct(sun: Beam, p: vec3f, n: vec3f, through: vec3f, cloud: bool, bounce: u32) -> vec3f {
    let flash = lamp_beam(p, n, through, cloud, bounce, 0u);
    let lamp = lamp_beam(p, n, through, cloud, bounce, 1u);
    var sunlit = vec3f(0.0);
    var shares = vec3f(strength(sun.light), strength(flash.light), strength(lamp.light));
    if bounce == 0u {
        sunlit = arrives(sun);
        shares.x = 0.0;
    }
    let total = shares.x + shares.y + shares.z;
    let at = random() * total;
    var one = sun;
    var share = shares.x;
    if at >= shares.x + shares.y {
        one = lamp;
        share = shares.z;
    } else if at >= shares.x {
        one = flash;
        share = shares.y;
    }
    if share <= 0.0 { return sunlit; }
    one.light *= total / share;
    return sunlit + arrives(one);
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

// The haze between the eye and a hit at `t`: a place in it, and what it does there.
struct Air { at: vec3f, u: f32, scatters: f32, clear: f32 }

fn haze(origin: vec3f, dir: vec3f, t: f32) -> Air {
    let reach = min(t, HAZE_REACH);
    let u = spread(1u);
    let s = reach * u.x;
    let p = origin + dir * s;
    let thick = params.haze * exp(-max(p.y + params.floor, 0.0) / HAZE_HEIGHT);
    let mean = params.haze * exp(-max(origin.y + params.floor + dir.y * reach * 0.5, 0.0) / HAZE_HEIGHT);
    return Air(p, u.y, thick * reach * exp(-thick * s), exp(-mean * reach));
}

// Light that the haze turns to the eye; `sunny` is how much of the sun gets there.
fn hazy(dir: vec3f, scatters: f32, sunny: f32) -> vec3f {
    let mu = dot(dir, params.sun.xyz);
    let g = 0.6;
    let phase = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
    let light = mix(params.horizon.rgb, params.zenith.rgb, 0.4) + 0.6 * params.flash * FLASH
        + params.sun_color.rgb * phase * sunny * (1.0 + SHAFT_POWER * params.shafts);
    return light * scatters;
}

struct Ray { start: vec3f, dir: vec3f }

// A ray through a pixel, one of those that all samples share out evenly.
fn through_pixel(id: vec2u, number: u32) -> Ray {
    let u = spread_at(number, 0u);
    let jitter = 0.5 + PIXEL_BLUR * sqrt(-2.0 * log(1.0 - u.x)) * vec2f(cos(2.0 * PI * u.y), sin(2.0 * PI * u.y));
    let ndc = (vec2f(id) + jitter) / vec2f(params.size) * 2.0 - 1.0;
    let dir = params.forward.xyz + ndc.x * params.right.xyz - ndc.y * params.up.xyz;
    if params.lens <= 0.0 { return Ray(params.eye.xyz, normalize(dir)); }
    let on = spread_at(number, OPENING);
    let shift = params.lens * sqrt(on.x) * (cos(2.0 * PI * on.y) * normalize(params.right.xyz)
        + sin(2.0 * PI * on.y) * normalize(params.up.xyz));
    return Ray(params.eye.xyz + shift, normalize(dir * params.focus - shift));
}

const DULL = WATER | GLASS | LEAF | PUFF | BALL;
const RELIEF_DEEP = 1.6;

// How large a pixel is on a face, in texels of a block.
fn pixel_on(p: vec3f) -> f32 {
    return distance(p, params.eye.xyz) * 32.0 * length(params.up.xyz) / f32(params.size.y);
}

fn height_at(image: Image, at: vec2f) -> f32 {
    let last = vec2f(f32(image.width), f32(image.height)) - 1.0;
    let low = floor(at);
    let part = at - low;
    var rows = vec2f(0.0);
    for (var y = 0u; y < 2u; y++) {
        var pair = vec2f(0.0);
        for (var x = 0u; x < 2u; x++) {
            let near = vec2u(clamp(low + vec2f(f32(x), f32(y)), vec2f(0.0), last));
            pair[x] = dot(unpack4x8unorm(texels[image.offset + near.y * image.width + near.x]).rgb, vec3f(0.3, 0.6, 0.1));
        }
        rows[y] = mix(pair.x, pair.y, part.x);
    }
    return mix(rows.x, rows.y, part.y);
}

const METAL = 0.79;
const SHAFT_POWER = 5.0;

// How smooth a face is and how much of the light it mirrors, from straight before it to along it.
struct Polish { even: f32, metal: bool, mirrors: vec3f }

fn polish_at(s: Surface, albedo: vec3f, n: vec3f, dir: vec3f) -> Polish {
    let own = f32((s.flags >> 8u) & 127u) / 127.0;
    if !EFFECTS || params.shine <= 0.0 || own <= 0.0 || (s.flags & DULL) != 0u { return Polish(0.0, false, vec3f(0.0)); }
    let metal = own >= METAL;
    let straight = select(vec3f(0.04), max(albedo, vec3f(0.35)), metal);
    let aside = pow(1.0 - clamp(-dot(dir, n), 0.0, 1.0), 5.0);
    return Polish(own, metal, params.shine * (straight + (max(vec3f(own), straight) - straight) * aside) * min(own * 2.0, 1.0));
}

// The sun in a smooth face, as a share of its light.
fn glint(polish: Polish, n: vec3f, dir: vec3f, to_sun: vec3f) -> vec3f {
    let sharp = exp2(3.0 + 7.0 * polish.even);
    return polish.mirrors * (sharp + 8.0) / (8.0 * PI) * pow(max(dot(n, normalize(to_sun - dir)), 0.0), sharp) * max(dot(n, to_sun), 0.0);
}

// The normal of a face whose brighter texels stand out; far away, where texels are too small to tell apart, it is flat.
fn embossed(s: Surface, uv: vec2f, n: vec3f, p: vec3f) -> vec3f {
    if !EFFECTS || params.relief <= 0.0 || (s.flags & DULL) != 0u { return n; }
    // How large a pixel is on the face, in texels of a block.
    let seen = distance(p, params.eye.xyz) * 32.0 * length(params.up.xyz) / f32(params.size.y);
    let deep = params.relief * RELIEF_DEEP * (1.0 - smoothstep(0.3, 1.0, seen));
    if deep <= 0.0 { return n; }
    let image = images[s.texture];
    let at = uv * vec2f(f32(image.width), f32(image.height)) - 0.5;
    let slope = vec2f(height_at(image, at + vec2f(0.5, 0.0)) - height_at(image, at - vec2f(0.5, 0.0)),
        height_at(image, at + vec2f(0.0, 0.5)) - height_at(image, at - vec2f(0.0, 0.5)));
    let geometric = vec3f(s.nx, s.ny, s.nz);
    let turn = f32((s.flags >> 16u) & 0x7fffu) / 32768.0 * 2.0 * PI;
    let axes = basis(geometric);
    let rows = axes[0] * cos(turn) + axes[1] * sin(turn);
    let columns = cross(geometric, rows) * select(1.0, -1.0, (s.flags >> 31u) != 0u);
    return normalize(n - deep * (rows * slope.x + columns * slope.y));
}

fn ripples(n: vec3f, p: vec3f) -> vec3f {
    let ripple = 0.03 * vec3f(sin(p.x * 3.1 + p.z * 1.7), 0.0, cos(p.z * 2.7 - p.x * 1.3));
    return normalize(n + ripple * abs(n.y));
}

// What rain and snow make of a surface: its colour, how much of it is a puddle, and how polished it is.
struct Ground { albedo: vec3f, puddle: f32, gloss: f32 }

fn weathered(s: Surface, albedo: vec3f, p: vec3f) -> Ground {
    let wet = params.weather.x;
    let white = params.weather.y;
    if (s.flags & OPEN) == 0u || wet + white <= 0.0 { return Ground(albedo, 0.0, s.gloss); }
    let at = p.xz + params.weather.zw;
    var puddle = 0.0;
    if (s.flags & LEAF) == 0u {
        let low = 0.75 * patches(at * 0.28) + 0.25 * patches(at * 1.3);
        puddle = smoothstep(0.0, 0.05, low - 1.0 + 0.62 * wet);
    }
    let c = albedo * mix(1.0, 0.55, wet) * mix(1.0, 0.45, puddle);
    let texel_at = floor(at * 16.0) / 16.0 + 0.03;
    let bare = 0.65 * patches(texel_at * 0.8) + 0.35 * patches(texel_at * 5.0);
    let covered = white > 0.0 && bare < white * 1.05;
    if covered { return Ground(vec3f(0.80, 0.84, 0.90), 0.0, 0.0); }
    return Ground(c, puddle, max(s.gloss, 0.45 * wet * (1.0 - puddle)));
}

// Rings of drops on a puddle.
fn rings(n: vec3f, p: vec3f) -> vec3f {
    if params.zenith.w <= 0.0 { return n; }
    let at = (p.xz + params.weather.zw) * 2.2;
    var tilt = vec2f(0.0);
    for (var i = 0u; i < 2u; i++) {
        let place = at + f32(i) * vec2f(17.3, 9.7);
        let cell = floor(place);
        let turn = params.second * 1.7 + chance(cell + 211.0);
        let t = fract(turn);
        let shift = floor(turn) * vec2f(3.0, 7.0);
        let middle = 0.25 + 0.5 * vec2f(chance(cell + shift), chance(cell + shift + 91.0));
        let to = place - cell - middle;
        let d = max(length(to), 0.001);
        let ring = sin((d - t * 0.5) * 50.0) * exp(-pow((d - t * 0.5) * 14.0, 2.0)) * (1.0 - t);
        tilt += to / d * ring;
    }
    return normalize(n + 0.12 / (1.0 + 0.08 * distance(p, params.eye.xyz)) * min(2.0 * params.zenith.w, 1.0) * vec3f(tilt.x, 0.0, tilt.y));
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
        let p = origin + dir * hit.t + n * 0.0008;
        let ground = weathered(s, decode(texel(s, hit.bary).rgb) * vec3f(s.tr, s.tg, s.tb), p);
        let albedo = ground.albedo;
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
        } else if ground.puddle > 0.0 && random() < ground.puddle * fresnel(-dot(dir, n), 0.04) {
            dir = reflect(dir, rings(n, p));
            origin = p;
        } else if (s.flags & GLASS) != 0u && random() < fresnel(-dot(dir, n), 0.04) {
            dir = reflect(dir, n);
            origin = p;
        } else {
            return Look(through * max(albedo, vec3f(0.01)), embossed(s, place_on(s, hit.bary), n, p));
        }
    }
    return Look(vec3f(0.0), vec3f(0.0));
}

// One turn of the loop is one step of a path with all rays to lights that it needs. A pixel whose path has ended
// starts its next sample at once, so short paths do not wait for the long ones of their neighbours.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) place: vec3u) {
    let id = vec2u(place.x, place.y + params.row);
    if any(id >= params.size) || params.first >= params.end { return; }
    let at = id.y * params.size.x + id.x;
    begin(id);
    var sum = pixels[at];

    var starts = true;
    var bounce = 0u;
    var origin = vec3f(0.0);
    var dir = vec3f(0.0);
    var through = vec3f(1.0);
    var light = vec3f(0.0);
    var plain = vec3f(0.0);
    var clear = 1.0;
    var distance = 0.0;
    var seen = false;
    var first_color = vec3f(0.0);
    var first_normal = vec3f(0.0);
    var next = params.first;

    loop {
        if starts {
            if next == params.end { break; }
            seed(next);
            next += 1u;
            starts = false;
            bounce = 0u;
            let ray = through_pixel(id, sample);
            origin = ray.start;
            dir = ray.dir;
            through = vec3f(1.0);
            light = vec3f(0.0);
            plain = vec3f(0.0);
            clear = 1.0;
            seen = false;
            first_color = vec3f(0.0);
            first_normal = vec3f(0.0);
        }

        from_eye = bounce == 0u;
        let hit = trace(origin, dir, FAR, false);
        from_eye = false;
        if bounce == 0u {
            distance = hit.t;
            if params.haze > 0.0 {
                let air = haze(origin, dir, hit.t);
                clear = air.clear;
                let shaded = trace(air.at, toward_sun(vec2f(random(), air.u)), FAR, true).found;
                plain = hazy(dir, air.scatters, select(1.0, 0.0, shaded));
            }
        }

        if !hit.found {
            let c = through * sky(dir, !seen);
            if seen { light += c; } else { plain += c * clear; }
            starts = true;
        } else {
            var s = surface_at(hit.surface);
            let geometric = vec3f(s.nx, s.ny, s.nz);
            let ball = (s.flags & BALL) != 0u;
            let puff = (s.flags & PUFF) != 0u;
            let leaf = (s.flags & LEAF) != 0u;
            var on = vec3f(0.0, 0.0, 1.0);
            var n = select(geometric, -geometric, dot(geometric, dir) > 0.0);
            if ball { on = on_ball(s, hit.bary); n = ball_normal(s, on); }
            let px = texel(s, hit.bary);
            let inside = origin + dir * hit.t;
            let ground = weathered(s, decode(px.rgb) * vec3f(s.tr, s.tg, s.tb), inside);
            let albedo = ground.albedo;
            s.gloss = ground.gloss;
            var p = inside + n * 0.0008;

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
            } else if ground.puddle > 0.0 && lot(bounce, REFLECTS) < ground.puddle * fresnel(-dot(dir, n), 0.04) {
                dir = reflect(dir, rings(n, p));
                origin = p;
            } else if (s.flags & GLASS) != 0u && lot(bounce, REFLECTS) < fresnel(-dot(dir, n), 0.04) {
                dir = reflect(dir, n);
                origin = p;
            } else {
                var polish = Polish(0.0, false, vec3f(0.0));
                if seen {
                    through *= albedo;
                } else {
                    seen = true;
                    let first_albedo = max(albedo, vec3f(0.01));
                    let power = GLOW_POWER * s.emission;
                    if (s.flags & GLOWS) != 0u {
                        plain += through * decode(px.rgb) * smoothstep(0.35, 0.9, strength(px.rgb)) * power * clear;
                    }
                    if puff {
                        let glow = first_albedo * select(1.0, mix(0.45, 1.1, on.z), ball) * power;
                        if bounce == 0u { plain += glow * clear; } else { light += albedo / first_albedo * glow; }
                    }
                    first_color = through * first_albedo;
                    if !puff {
                        n = embossed(s, place_on(s, hit.bary), n, p);
                        polish = polish_at(s, albedo, n, dir);
                    }
                    first_normal = n;
                    through = albedo / first_albedo;
                }

                let to_sun = toward_sun(draw(bounce, 0u));
                let facing = dot(n, to_sun);
                var sun = Beam(p, FAR, to_sun, vec3f(0.0));
                if puff {
                    p = inside;
                    let g = PUFF_FORWARD;
                    let bend = 1.0 + g * g - 2.0 * g * dot(dir, to_sun);
                    // The side of a ball that looks at the sun is brighter; the mean stays 1.
                    let side = select(1.0, 0.4 + 1.6 * max(facing + 0.5, 0.0) / 1.5, ball);
                    sun.start = p;
                    sun.light = side * through * params.sun_color.rgb * (1.0 - g * g) / (4.0 * PI * bend * sqrt(bend));
                } else if facing > 0.0 {
                    var c = facing / PI;
                    if s.gloss > 0.0 {
                        c += s.gloss * 0.35 * pow(max(dot(n, normalize(to_sun - dir)), 0.0), 24.0) * facing;
                    }
                    sun.light = through * params.sun_color.rgb * (c + glint(polish, n, dir, to_sun) / max(albedo, vec3f(0.01)));
                } else if leaf {
                    sun.start = p - n * 0.0016;
                    sun.light = through * params.sun_color.rgb * -facing * LEAF_THROUGH / PI;
                }
                light += direct(sun, p, n, through, puff, bounce);

                var keep = 1.0;
                if bounce >= SURE_BOUNCES { keep = clamp(strength(through), 0.05, 0.95); }
                if bounce == params.bounces || random() >= keep {
                    starts = true;
                } else {
                    through /= keep;
                    origin = p;
                    let shines = !puff && s.gloss > 0.0
                        && lot(bounce, SHINES) < s.gloss * 0.25 + fresnel(-dot(dir, n), 0.04) * s.gloss;
                    let passes = !puff && !shines && leaf && lot(bounce, PASSES) < LEAF_THROUGH;
                    let u = draw(bounce, 1u);
                    let mirrors = strength(polish.mirrors);
                    if puff {
                        dir = scattered(dir, u);
                    } else if random() < mirrors {
                        let rough = (1.0 - polish.even) * (1.0 - polish.even);
                        through *= polish.mirrors / mirrors / max(albedo, vec3f(0.01));
                        dir = normalize(reflect(dir, n) + cosine(n, u) * rough);
                    } else {
                        if passes { origin = p - n * 0.0016; }
                        let blur = cosine(select(n, -n, passes), u);
                        dir = select(blur, normalize(reflect(dir, n) + blur * 0.25), shines);
                    }
                }
            }
            bounce += 1u;
            starts = starts || bounce > params.bounces;
        }

        if starts {
            let lit = min(light, vec3f(24.0)) * clear;
            sum.lit += vec4f(lit, distance);
            sum.plain += vec4f(plain, f32(1u + params.looks));
            sum.albedo += vec4f(first_color, select(0.0, 1.0, seen));
            sum.normal += vec4f(first_normal, select(0.0, 1.0, seen));
            sum.exact += vec4f(plain + lit * first_color, 1.0);
            for (var more = 1u; more <= params.looks; more++) {
                let ray = through_pixel(id, params.samples * more + sample);
                let other = look(ray.start, ray.dir);
                sum.albedo += vec4f(other.albedo, 0.0);
                sum.normal += vec4f(other.normal, 0.0);
            }
        }
    }
    pixels[at] = sum;
}
