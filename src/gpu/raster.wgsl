// The same scene without rays: triangles are drawn over one another, the sun comes through maps of
// depth, and all other light from probes that `bake` has filled once. Goes after trace.wgsl.

// A lattice of probes: the first probe and the step, how many there are, and where they start.
struct Lattice { first: vec4f, count: vec4u }
struct Painting {
    // From the origin of the meshes to the map of shadows: near and far.
    sunward: array<mat4x4f, 2>,
    // Size of a texel of each map in blocks, and the depth of the maps in blocks.
    texels: vec4f,
    lattices: array<Lattice, 2>,
}
// A brick of probes to fill: its first probe and the step, where it starts, and what its rays are shuffled by.
struct Place { first: vec4f, start: u32, seed_x: u32, seed_y: u32, seed_z: u32 }
struct Baking { places: array<Place, 8>, count: u32, rays: u32 }
// Mean light from six sides, x+ x- y+ y- z+ z-, as half floats; the last half says if the probe is in the open.
struct Probe { sides: array<vec2u, 6> }

@group(0) @binding(9) var<uniform> baking: Baking;
@group(0) @binding(10) var<storage, read_write> baked: array<Probe>;
@group(0) @binding(11) var<storage, read> probes: array<Probe>;
@group(0) @binding(12) var<uniform> painting: Painting;
@group(0) @binding(13) var still_near: texture_depth_2d;
@group(0) @binding(14) var still_far: texture_depth_2d;
@group(0) @binding(15) var moving_near: texture_depth_2d;
@group(0) @binding(16) var nearer: sampler_comparison;
@group(0) @binding(17) var drawn: texture_2d<f32>;
@group(0) @binding(18) var<storage, read_write> packed: array<u32>;
@group(0) @binding(19) var depths: texture_depth_multisampled_2d;
// How much light around a pixel does not get into a corner, and how far ahead the pixel is.
@group(0) @binding(20) var<storage, read_write> cornering: array<vec2f>;
@group(0) @binding(21) var<storage, read> corners: array<vec2f>;

// Probes of a lattice lie brick by brick.
const BRICK = vec3u(16u, 8u, 16u);
const BRICK_PROBES = 2048u;
const TINY = 0.05;
const TAPS = 12u;
const TAPS_SOFT = 40u;
// Cosine of the radius from which on the sun is wide enough to need more taps.
const SUN_WIDE = 0.99985;
const MIRROR_REACH = 160.0;
// Places that a look through the haze stops at to see if the sun gets there, and how far the last one is.
const SHAFTS = 10u;
const SHAFTS_CLEAR = 32u;
const SHAFT_REACH = 90.0;
const FLASHES = 12u;
const SIDES = array<vec3f, 6>(vec3f(1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, -1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, -1.0));

// Light that comes to a place along a ray, after a few bounces.
fn incoming(start: vec3f, along: vec3f, hidden: ptr<function, bool>) -> vec3f {
    var origin = start;
    var dir = along;
    var through = vec3f(1.0);
    var light = vec3f(0.0);
    for (var step = 0u; step <= params.bounces; step++) {
        let hit = trace(origin, dir, FAR, false);
        if !hit.found { return light + through * sky(dir, false); }
        let s = surface_at(hit.surface);
        let geometric = vec3f(s.nx, s.ny, s.nz);
        let behind = dot(geometric, dir) > 0.0;
        if step == 0u && behind && (s.flags & 0xffu) == 0u && hit.t < 1.0 { *hidden = true; }
        let n = select(geometric, -geometric, behind);
        if (s.flags & (WATER | GLASS)) != 0u {
            origin += dir * (hit.t + 0.001);
            continue;
        }
        let p = origin + dir * hit.t + n * 0.0008;
        through *= weathered(s, decode(texel(s, hit.bary).rgb) * vec3f(s.tr, s.tg, s.tb), p).albedo;
        let to_sun = toward_sun(vec2f(random(), random()));
        let sun = Beam(p, FAR, to_sun, through * params.sun_color.rgb * max(dot(n, to_sun), 0.0) / PI);
        light += direct(sun, p, n, through, false, EVEN_BOUNCES);
        origin = p;
        dir = cosine(n, vec2f(random(), random()));
    }
    return light;
}

@compute @workgroup_size(64)
fn bake(@builtin(global_invocation_id) id: vec3u) {
    let brick = id.x / BRICK_PROBES;
    if brick >= baking.count { return; }
    let place = baking.places[brick];
    let number = id.x % BRICK_PROBES;
    let cell = vec3u(number % BRICK.x, number / BRICK.x % BRICK.y, number / (BRICK.x * BRICK.y));
    let p = place.first.xyz + vec3f(cell) * place.first.w;
    state = mixed(vec3u(number, mixed(vec3u(place.seed_x, place.seed_y, place.seed_z)), 5u));
    from_eye = false;
    var sums = array<vec4f, 6>();
    var inside = 0u;
    for (var i = 0u; i < baking.rays; i++) {
        let z = 1.0 - 2.0 * (f32(i) + random()) / f32(baking.rays);
        let a = 2.0 * PI * fract(f32(i) * 0.61803399 + random() / f32(baking.rays));
        let r = sqrt(max(0.0, 1.0 - z * z));
        let dir = vec3f(r * cos(a), z, r * sin(a));
        var hidden = false;
        let light = min(incoming(p, dir, &hidden), vec3f(12.0));
        inside += select(0u, 1u, hidden);
        if i == 7u && inside > 3u { break; }
        for (var k = 0u; k < 6u; k++) {
            let w = max(dot(dir, SIDES[k]), 0.0);
            sums[k] += vec4f(light * w, w);
        }
    }
    let open = select(1.0, 0.0, inside * 5u > baking.rays || inside > 3u && baking.rays < 16u);
    let at = place.start + number;
    for (var k = 0u; k < 6u; k++) {
        var c = sums[k].rgb / max(sums[k].w, 1e-4);
        if params.lamps > params.flashes {
            c += arrives(lamp_beam(p, SIDES[k], vec3f(1.0), false, EVEN_BOUNCES, 1u));
        }
        baked[at].sides[k] = vec2u(pack2x16float(c.rg), pack2x16float(vec2f(c.b, open)));
    }
}

// What light the open sky would give; far places know no better.
fn outdoors(n: vec3f) -> vec3f {
    let above = mix(params.horizon.rgb, params.zenith.rgb, 0.6);
    let below = 0.25 * (above + params.sun_color.rgb * max(params.sun.y, 0.0) / PI);
    return mix(below, above, 0.5 + 0.5 * n.y);
}

fn probe_at(lattice: Lattice, cell: vec3u) -> u32 {
    let row = lattice.count.xyz / BRICK;
    let brick = cell / BRICK;
    let own = cell % BRICK;
    return lattice.count.w + ((brick.z * row.y + brick.y) * row.x + brick.x) * BRICK_PROBES
        + (own.z * BRICK.y + own.y) * BRICK.x + own.x;
}

struct Around { light: vec3f, sure: f32 }

fn from_lattice(k: u32, p: vec3f, n: vec3f) -> Around {
    let lattice = painting.lattices[k];
    let at = (p - lattice.first.xyz) / lattice.first.w;
    let last = vec3f(lattice.count.xyz) - 2.0;
    if any(at < vec3f(0.0)) || any(at > last) { return Around(vec3f(0.0), 0.0); }
    let low = vec3u(at);
    let part = fract(at);
    let square = n * n;
    var sum = vec4f(0.0);
    for (var i = 0u; i < 8u; i++) {
        let step = vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u);
        let cell = low + step;
        let far = mix(1.0 - part, part, vec3f(step));
        let probe = probe_at(lattice, cell);
        var light = vec3f(0.0);
        var open = 0.0;
        for (var axis = 0u; axis < 3u; axis++) {
            let side = probes[probe].sides[axis * 2u + select(1u, 0u, n[axis] >= 0.0)];
            let rest = unpack2x16float(side.y);
            light += square[axis] * vec3f(unpack2x16float(side.x), rest.x);
            open = rest.y;
        }
        sum += vec4f(light, 1.0) * (far.x * far.y * far.z * open + 1e-6 * open);
    }
    if sum.w <= 0.0 { return Around(vec3f(0.0), 0.0); }
    let edge = min(min(min(at.x, at.y), at.z), min(min(last.x - at.x, last.y - at.y), last.z - at.z));
    return Around(sum.rgb / sum.w, clamp(edge / 4.0, 0.0, 1.0));
}

// A lightning makes the light of the sky stronger wherever it gets.
fn lightened(light: vec3f) -> vec3f {
    return light * (1.0 + params.flash * FLASH / max(strength(params.zenith.rgb + params.horizon.rgb) * 0.5, 0.05));
}

// Light from everywhere but the sun, as the mean over what a surface sees.
fn ambient(p: vec3f, n: vec3f) -> vec3f {
    let fine = from_lattice(0u, p + n * 0.5, n);
    if fine.sure >= 1.0 { return lightened(fine.light); }
    let coarse = from_lattice(1u, p + n * 1.5, n);
    return lightened(mix(mix(outdoors(n), coarse.light, coarse.sure), fine.light, fine.sure));
}

// What a pane, water or a puddle mirrors.
fn mirrored(p: vec3f, n: vec3f, dir: vec3f) -> vec3f {
    let hit = reflected(p + n * 0.01, dir);
    if !hit.found { return min(sky(dir, true), vec3f(12.0)); }
    let s = surface_at(hit.surface);
    let own = decode(texel(s, hit.bary).rgb);
    let glow = own * GLOW_POWER * s.emission;
    if (s.flags & PUFF) != 0u { return min(glow * vec3f(s.tr, s.tg, s.tb), vec3f(12.0)); }
    let place = p + dir * hit.t;
    let geometric = vec3f(s.nx, s.ny, s.nz);
    let side = select(geometric, -geometric, dot(geometric, dir) > 0.0);
    let albedo = weathered(s, own * vec3f(s.tr, s.tg, s.tb), place).albedo;
    let sun = params.sun_color.rgb * max(dot(side, params.sun.xyz), 0.0) / PI * sunny(place, side, dir.xz * 971.0);
    return albedo * (sun + ambient(place, side)) + glow;
}

// What a ray from a mirror meets; smoke, rain and water are not worth a look, fire and lightnings are.
fn reflected(origin: vec3f, dir: vec3f) -> Hit {
    var query: ray_query;
    rayQueryInitialize(&query, world, RayDesc(0u, SEEN, 0.001, MIRROR_REACH, origin, dir));
    while rayQueryProceed(&query) {
        let near = rayQueryGetCandidateIntersection(&query);
        if near.kind == RAY_QUERY_INTERSECTION_TRIANGLE {
            let surface = index_of(near.instance_custom_data, near.geometry_index, near.primitive_index);
            let s = surface_at(surface);
            let thick = select(1.0, s.gloss * min(s.emission, 1.0), (s.flags & PUFF) != 0u);
            if (s.flags & WATER) == 0u && texel(s, near.barycentrics).a * thick > 0.5 {
                rayQueryConfirmIntersection(&query);
            }
        }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    if hit.kind == RAY_QUERY_INTERSECTION_NONE { return Hit(false, MIRROR_REACH, 0u, vec2f(0.0)); }
    return Hit(true, hit.t, index_of(hit.instance_custom_data, hit.geometry_index, hit.primitive_index), hit.barycentrics);
}

fn on_map(k: u32, p: vec3f) -> vec3f {
    let at = painting.sunward[k] * vec4f(p, 1.0);
    return vec3f(at.x * 0.5 + 0.5, 0.5 - at.y * 0.5, at.z);
}

fn sunny(p: vec3f, n: vec3f, pixel: vec2f) -> f32 {
    let close = on_map(0u, p + n * 1.5 * painting.texels.x);
    let near = all(abs(close.xy - 0.5) < vec2f(0.49));
    let k = select(1u, 0u, near);
    let at = select(on_map(1u, p + n * 1.5 * painting.texels.y), close, near);
    if !near && any(abs(at.xy - 0.5) > vec2f(0.499)) { return 1.0; }
    let turn = 2.0 * PI * fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
    let texel_size = 1.0 / f32(textureDimensions(still_near).x);
    // How far off the thing is that throws the shadow says how soft the edge is.
    var gaps = 0.0;
    var found = 0.0;
    let side = f32(textureDimensions(still_near).x);
    for (var i = 0u; i < 6u; i++) {
        let r = sqrt((f32(i) + 0.5) / 6.0) * 0.12 / painting.texels[k] * texel_size;
        let a = turn + f32(i) * 2.39996;
        let spot = vec2i((at.xy + r * vec2f(cos(a), sin(a))) * side);
        var depth = 0.0;
        if near {
            depth = min(textureLoad(still_near, spot, 0), textureLoad(moving_near, spot, 0));
        } else {
            depth = textureLoad(still_far, spot, 0);
        }
        if depth < at.z { gaps += at.z - depth; found += 1.0; }
    }
    if found == 0.0 { return 1.0; }
    let soft = gaps / found * painting.texels.z * tan(acos(params.sun.w));
    let wide = soft / painting.texels[k];
    let large = EFFECTS && params.sun.w < SUN_WIDE;
    let reach = clamp(wide, 0.8, select(24.0, 60.0, large)) * texel_size;
    let taps = select(TAPS, TAPS_SOFT, large && wide > 24.0);
    var lit = 0.0;
    for (var i = 0u; i < taps; i++) {
        let r = sqrt((f32(i) + 0.5) / f32(taps)) * reach;
        let a = turn + f32(i) * 2.39996;
        let spot = at.xy + r * vec2f(cos(a), sin(a));
        if near {
            lit += min(textureSampleCompareLevel(still_near, nearer, spot, at.z),
                textureSampleCompareLevel(moving_near, nearer, spot, at.z));
        } else {
            lit += textureSampleCompareLevel(still_far, nearer, spot, at.z);
        }
    }
    return lit / f32(taps);
}

struct Seen {
    @builtin(position) @invariant at: vec4f,
    @location(0) uv: vec2f,
    @location(1) p: vec3f,
    @location(2) @interpolate(flat, either) surface: u32,
}

fn projected(p: vec3f) -> vec4f {
    let v = p - params.eye.xyz;
    let x = dot(v, params.right.xyz) / dot(params.right.xyz, params.right.xyz);
    let y = dot(v, params.up.xyz) / dot(params.up.xyz, params.up.xyz);
    return vec4f(x, y, TINY, dot(v, params.forward.xyz));
}

fn corner_uv(s: Surface, corner: u32) -> vec2f {
    if corner == 0u { return vec2f(s.uv0x, s.uv0y); }
    if corner == 1u { return vec2f(s.uv1x, s.uv1y); }
    return vec2f(s.uv2x, s.uv2y);
}

const BLENDS = WATER | GLASS | PUFF;

fn shown(p: vec3f, corner: u32, base: u32) -> Seen {
    let surface = base + corner / 3u;
    let s = surface_at(surface);
    var at = projected(p);
    if (s.flags & BLENDS) != 0u { at = vec4f(0.0, 0.0, -1.0, 1.0); }
    return Seen(at, corner_uv(s, corner % 3u), p, surface);
}

@vertex
fn stands(@location(0) p: vec3f, @builtin(vertex_index) corner: u32, @builtin(instance_index) base: u32) -> Seen {
    return shown(p, corner, base);
}

@vertex
fn floats(@location(0) p: vec3f, @location(1) surface: u32, @builtin(vertex_index) corner: u32) -> Seen {
    let s = surface_at(surface);
    return Seen(projected(p), corner_uv(s, corner % 3u), p, surface);
}

struct Shade { @builtin(position) at: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat, either) surface: u32 }

fn shades(p: vec3f, corner: u32, base: u32, k: u32) -> Shade {
    let surface = base + corner / 3u;
    let s = surface_at(surface);
    var at = painting.sunward[k] * vec4f(p, 1.0);
    if (s.flags & WATER) != 0u { at = vec4f(0.0, 0.0, -1.0, 1.0); }
    return Shade(at, corner_uv(s, corner % 3u), surface);
}

@vertex
fn shades_near(@location(0) p: vec3f, @builtin(vertex_index) corner: u32, @builtin(instance_index) base: u32) -> Shade {
    return shades(p, corner, base, 0u);
}

@vertex
fn shades_far(@location(0) p: vec3f, @builtin(vertex_index) corner: u32, @builtin(instance_index) base: u32) -> Shade {
    return shades(p, corner, base, 1u);
}

// Glass and smoke stop a part of the light: so many texels of the map, spread evenly.
@fragment
fn cut(in: Shade) {
    let s = surface_at(in.surface);
    let image = images[s.texture];
    var alpha = texel_at(image, vec2i(floor(in.uv * vec2f(f32(image.width), f32(image.height))))).a;
    if (s.flags & (GLASS | PUFF)) == 0u {
        if alpha <= 0.5 { discard; }
        return;
    }
    if (s.flags & PUFF) != 0u { alpha *= s.gloss * PUFF_SHADE * (1.0 - min(s.emission, 1.0)); }
    let even = fract(52.9829189 * fract(dot(floor(in.at.xy) + f32(in.surface % 64u) * 5.588238, vec2f(0.06711056, 0.00583715))));
    if even >= alpha { discard; }
}

fn texel_at(image: Image, at: vec2i) -> vec4f {
    let near = vec2u(clamp(at, vec2i(0), vec2i(i32(image.width), i32(image.height)) - 1));
    return unpack4x8unorm(texels[image.offset + near.y * image.width + near.x]);
}

// The mean of a texture over a pixel, its colour as light.
fn texture_over(s: Surface, uv: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
    let image = images[s.texture];
    let size = vec2f(f32(image.width), f32(image.height));
    let wide = clamp(u32(ceil(length(dx * size))), 2u, 6u);
    let high = clamp(u32(ceil(length(dy * size))), 2u, 6u);
    var sum = vec4f(0.0);
    for (var y = 0u; y < high; y++) {
        for (var x = 0u; x < wide; x++) {
            let part = (vec2f(f32(x), f32(y)) + 0.5) / vec2f(f32(wide), f32(high)) - 0.5;
            let c = texel_at(image, vec2i(floor((uv + dx * part.x + dy * part.y) * size)));
            sum += vec4f(decode(c.rgb) * c.a, c.a);
        }
    }
    return vec4f(sum.rgb / max(sum.a, 1e-4), sum.a / f32(wide * high));
}

fn flashed(p: vec3f, n: vec3f, cloud: bool) -> vec3f {
    var light = vec3f(0.0);
    for (var i = 0u; i < min(params.flashes, FLASHES); i++) {
        let to = lamps[i].center.xyz - p;
        let d2 = max(dot(to, to), 0.25);
        let c = lamps[i].color.rgb * LAMP_POWER * falls(n, to / sqrt(d2), cloud) / d2 / PI;
        if strength(c) < 0.02 { continue; }
        let far = sqrt(d2) - 0.8;
        if !cloud && far > 0.2 && trace(p + n * 0.01, to / sqrt(d2), far, true).found { continue; }
        light += c;
    }
    return light;
}

// The part of the way to a place that the sun shines on, for shafts of light in the haze.
fn sunlit(p: vec3f, pixel: vec2f) -> f32 {
    if params.haze <= 0.0 || strength(params.sun_color.rgb) < 0.5 { return 0.6; }
    let to = p - params.eye.xyz;
    let places = select(SHAFTS, SHAFTS_CLEAR, EFFECTS && params.shafts > 0.0);
    let way = to * min(1.0, SHAFT_REACH / length(to)) / f32(places);
    let shift = fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
    var sum = 0.0;
    for (var i = 0u; i < places; i++) {
        let place = params.eye.xyz + way * (f32(i) + shift);
        let close = on_map(0u, place);
        if all(abs(close.xy - 0.5) < vec2f(0.49)) {
            sum += min(textureSampleCompareLevel(still_near, nearer, close.xy, close.z),
                textureSampleCompareLevel(moving_near, nearer, close.xy, close.z));
        } else {
            let far = on_map(1u, place);
            sum += textureSampleCompareLevel(still_far, nearer, far.xy, far.z);
        }
    }
    return sum / f32(places);
}

fn through_air(p: vec3f, c: vec3f, sun: f32) -> vec3f {
    let to = p - params.eye.xyz;
    let far = length(to);
    let reach = min(far, HAZE_REACH);
    let mean = params.haze * exp(-max(params.eye.y + params.floor + to.y / far * reach * 0.5, 0.0) / HAZE_HEIGHT);
    let clear = exp(-mean * reach);
    return c * clear + hazy(to / far, 1.0 - clear, sun);
}

const CORNER_REACH = 1.1;
const CORNER_TAPS = 16u;
const CORNER_POWER = 2.6;
// How many pixels a corner reaches at most, as a share of the height of the picture.
const CORNER_WIDEST = 0.2;

fn far_at(at: vec2i) -> f32 { return TINY / max(textureLoad(depths, at, 0), TINY / FAR); }

fn place_at(at: vec2i, far: f32) -> vec3f {
    let part = (vec2f(at) + 0.5) / vec2f(params.size) * 2.0 - 1.0;
    return params.eye.xyz + far * (params.forward.xyz + part.x * params.right.xyz - part.y * params.up.xyz);
}

// The shorter way from a pixel to its neighbours on both sides, so that an edge does not bend the face.
fn slope_at(at: vec2i, step: vec2i, p: vec3f) -> vec3f {
    let last = vec2i(params.size) - 1;
    let on = place_at(at + step, far_at(min(at + step, last))) - p;
    let back = p - place_at(at - step, far_at(max(at - step, vec2i(0))));
    return select(back, on, dot(on, on) < dot(back, back));
}

// Looks for corners in the depth of the picture. Sixteen neighbours look at sixteen sets of places.
@compute @workgroup_size(8, 8)
fn corner(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= params.size) { return; }
    let at = vec2i(id.xy);
    let far = far_at(at);
    let pixels = CORNER_REACH / far * f32(params.size.y) * 0.5 / length(params.up.xyz);
    let share = smoothstep(2.0, 6.0, pixels);
    var stopped = 0.0;
    if share > 0.0 {
        let p = place_at(at, far);
        var n = normalize(cross(slope_at(at, vec2i(1, 0), p), slope_at(at, vec2i(0, 1), p)));
        n = select(n, -n, dot(n, p - params.eye.xyz) > 0.0);
        let own = (id.x % 4u) * 4u + (id.y % 4u);
        let turn = f32(own) / 16.0 * 2.0 * PI;
        let shift = (f32((own * 7u) % 16u) + 0.5) / 16.0;
        let widest = min(pixels, CORNER_WIDEST * f32(params.size.y));
        for (var i = 0u; i < CORNER_TAPS; i++) {
            let r = (f32(i) + shift) / f32(CORNER_TAPS) * widest + 1.0;
            let a = turn + f32(i) * 2.39996;
            let spot = at + vec2i(round(r * vec2f(cos(a), sin(a))));
            if any(spot < vec2i(0)) || any(spot >= vec2i(params.size)) { continue; }
            let way = place_at(spot, far_at(spot)) - p;
            let long = length(way);
            let near = max(1.0 - long / CORNER_REACH, 0.0);
            stopped += near * near * max(dot(way, n) / max(long, 0.001) - 0.08, 0.0);
        }
    }
    cornering[id.y * params.size.x + id.x] = vec2f(share * stopped / f32(CORNER_TAPS), far);
}

// The mean of the sixteen sets, without those that lie on something nearer or farther.
fn cornered(p: vec3f, pixel: vec2f) -> f32 {
    if !EFFECTS || params.contact <= 0.0 { return 1.0; }
    let far = dot(p - params.eye.xyz, params.forward.xyz);
    let at = vec2i(pixel);
    var stopped = 0.0;
    var found = 0.0;
    for (var i = 0; i < 16; i++) {
        let near = clamp(at + vec2i(i % 4, i / 4) - 2, vec2i(0), vec2i(params.size) - 1);
        let other = corners[u32(near.y) * params.size.x + u32(near.x)];
        if abs(other.y - far) < 0.04 * far + 0.05 { stopped += other.x; found += 1.0; }
    }
    return 1.0 - min(params.contact * CORNER_POWER * stopped / max(found, 1.0), 0.9);
}

struct Lit { colour: vec3f, alpha: f32 }

fn painted(in: Seen, texture: vec4f) -> Lit {
    state = mixed(vec3u(vec2u(in.at.xy), in.surface));
    var s = surface_at(in.surface);
    let ground = weathered(s, texture.rgb * vec3f(s.tr, s.tg, s.tb), in.p);
    let albedo = ground.albedo;
    s.gloss = ground.gloss;
    let dir = normalize(in.p - params.eye.xyz);
    let geometric = vec3f(s.nx, s.ny, s.nz);
    let n = select(geometric, -geometric, dot(geometric, dir) > 0.0);
    let bumpy = embossed(s, in.uv, n, in.p);
    let sun = sunny(in.p, n, in.at.xy) * select(0.0, 1.0, dot(n, params.sun.xyz) > 0.0 || (s.flags & LEAF) != 0u);
    let facing = dot(bumpy, params.sun.xyz);
    var direct_light = max(facing, 0.0) / PI;
    if s.gloss > 0.0 && facing > 0.0 {
        direct_light += s.gloss * 0.35 * pow(max(dot(bumpy, normalize(params.sun.xyz - dir)), 0.0), 24.0) * facing;
    }
    if (s.flags & LEAF) != 0u { direct_light += max(-facing, 0.0) * LEAF_THROUGH / PI; }
    let polish = polish_at(s, albedo, bumpy, dir);
    let corner = cornered(in.p, in.at.xy);
    var c = albedo * (params.sun_color.rgb * direct_light * sun + ambient(in.p, bumpy) * corner + flashed(in.p, bumpy, false));
    if strength(polish.mirrors) > 0.004 {
        let way = reflect(dir, bumpy);
        var around = ambient(in.p, way) * corner;
        let clear = smoothstep(0.45, 0.75, polish.even);
        if clear > 0.0 && strength(polish.mirrors) > 0.02 { around = mix(around, mirrored(in.p, n, way), clear); }
        c = c * (1.0 - polish.mirrors) + polish.mirrors * around
            + params.sun_color.rgb * sun * glint(polish, bumpy, dir, params.sun.xyz);
    }
    let wet = select(0.0, params.weather.x, (s.flags & (OPEN | LEAF)) == OPEN);
    if wet > 0.0 {
        // Where no puddle is, the grain of the ground breaks the picture in the film of water.
        let grain = floor((in.p.xz + params.weather.zw) * 16.0);
        let rough = 0.07 / (1.0 + 0.1 * distance(in.p, params.eye.xyz)) * (vec2f(chance(grain), chance(grain + 37.0)) - 0.5) * (1.0 - ground.puddle);
        let wave = normalize(rings(n, in.p) + vec3f(rough.x, 0.0, rough.y));
        let shine = fresnel(-dot(dir, wave), 0.04) * mix(0.5 * wet, 1.0, ground.puddle);
        if shine > 0.02 { c = mix(c, mirrored(in.p, n, reflect(dir, wave)), shine); }
    }
    if (s.flags & GLOWS) != 0u {
        c += texture.rgb * smoothstep(0.35, 0.9, strength(pow(texture.rgb, vec3f(1.0 / 2.2)))) * GLOW_POWER * s.emission;
    }
    if (s.flags & (GLASS | WATER)) != 0u {
        let water = (s.flags & WATER) != 0u;
        let wave = select(n, ripples(n, in.p), water);
        let shine = fresnel(-dot(dir, wave), select(0.04, 0.02, water));
        let body = select(texture.a, 0.55, water);
        let alpha = shine + (1.0 - shine) * body;
        c = (mirrored(in.p, n, reflect(dir, wave)) * shine + c * (1.0 - shine) * body) / alpha;
        return Lit(through_air(in.p, c, 0.6), alpha);
    }
    return Lit(through_air(in.p, c, sunlit(in.p, in.at.xy)), texture.a);
}

@fragment
fn solid(in: Seen) -> @location(0) vec4f {
    let texture = texture_over(surface_at(in.surface), in.uv, dpdx(in.uv), dpdy(in.uv));
    return vec4f(painted(in, texture).colour, 1.0);
}

@fragment
fn pierced(in: Seen) -> @location(0) vec4f {
    let texture = texture_over(surface_at(in.surface), in.uv, dpdx(in.uv), dpdy(in.uv));
    if texture.a < 0.25 { discard; }
    let lit = painted(in, texture);
    return vec4f(lit.colour, clamp((lit.alpha - 0.5) / 0.5 + 0.5, 0.0, 1.0));
}

fn puff(in: Seen, s: Surface) -> Lit {
    let texture = texel_at(images[s.texture],
        vec2i(floor(in.uv * vec2f(f32(images[s.texture].width), f32(images[s.texture].height)))));
    let albedo = decode(texture.rgb) * vec3f(s.tr, s.tg, s.tb);
    let dir = normalize(in.p - params.eye.xyz);
    let ball = (s.flags & BALL) != 0u;
    var n = -dir;
    var alpha = s.gloss * texture.a;
    var glow = albedo * GLOW_POWER * s.emission;
    var side = 1.0;
    if ball {
        let flat_part = vec2f(2.0 * in.uv.x - 1.0, 1.0 - 2.0 * in.uv.y);
        let on = vec3f(flat_part, sqrt(max(0.0, 1.0 - dot(flat_part, flat_part))));
        n = ball_normal(s, on);
        alpha *= min(1.5 * on.z, 1.0);
        glow *= mix(0.45, 1.1, on.z);
        side = 0.4 + 1.6 * max(dot(n, params.sun.xyz) + 0.5, 0.0) / 1.5;
    }
    let g = PUFF_FORWARD;
    let bend = 1.0 + g * g - 2.0 * g * dot(dir, params.sun.xyz);
    let sun = side * (1.0 - g * g) / (4.0 * PI * bend * sqrt(bend)) * sunny(in.p, n, in.at.xy);
    let c = albedo * (params.sun_color.rgb * sun + ambient(in.p, n) + flashed(in.p, n, true)) + glow;
    return Lit(through_air(in.p, c, 0.6), alpha);
}

@fragment
fn blended(in: Seen) -> @location(0) vec4f {
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    let s = surface_at(in.surface);
    var lit: Lit;
    if (s.flags & PUFF) != 0u { lit = puff(in, s); } else { lit = painted(in, texture_over(s, in.uv, dx, dy)); }
    return vec4f(lit.colour, clamp(lit.alpha, 0.0, 1.0));
}

struct Open { @builtin(position) at: vec4f, @location(0) ndc: vec2f }

@vertex
fn everywhere(@builtin(vertex_index) i: u32) -> Open {
    let at = vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0;
    return Open(vec4f(at, 0.0, 1.0), at);
}

@fragment
fn open_sky(in: Open) -> @location(0) vec4f {
    let dir = normalize(params.forward.xyz + in.ndc.x * params.right.xyz + in.ndc.y * params.up.xyz);
    let p = params.eye.xyz + dir * FAR;
    return vec4f(through_air(p, min(sky(dir, true), vec3f(24.0)), sunlit(p, in.at.xy)), 1.0);
}

// How many pixels a point blurs over, and how far ahead it is.
struct Blurred { reach: f32, far: f32 }

fn blur_at(at: vec2u) -> Blurred {
    let far = far_at(vec2i(at));
    let reach = params.lens * abs(1.0 / params.focus - 1.0 / far) * f32(params.size.y) * 0.5 / length(params.up.xyz);
    return Blurred(min(reach, WIDEST * f32(params.size.y)), far);
}

// The widest blur as a share of the height of the picture, and how close the places it looks at are.
const WIDEST = 0.018;
const BLUR_STEP = 1.0;

// What a lens makes of a pixel: things out of focus spill over it, but not over what is sharp before them.
fn drawn_at(i: u32) -> vec3f {
    let size = textureDimensions(drawn);
    let at = vec2u(i % size.x, i / size.x);
    var sum = textureLoad(drawn, at, 0).rgb;
    if params.lens <= 0.0 { return sum; }
    let own = blur_at(at);
    let widest = WIDEST * f32(size.y);
    var total = 1.0;
    var radius = BLUR_STEP;
    var angle = 0.0;
    while radius < widest {
        let near = vec2f(at) + radius * vec2f(cos(angle), sin(angle)) + 0.5;
        let place = vec2u(clamp(near, vec2f(0.0), vec2f(size) - 1.0));
        let other = blur_at(place);
        var reach = other.reach;
        if other.far > own.far { reach = min(reach, own.reach * 2.0); }
        sum += mix(sum / total, textureLoad(drawn, place, 0).rgb, smoothstep(radius - 0.5, radius + 0.5, reach));
        total += 1.0;
        angle += 2.39996;
        radius += BLUR_STEP / radius;
    }
    return sum / total;
}

// Three halves to a pixel, one after another, two pixels at once.
@compute @workgroup_size(64)
fn pack(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let pair = id.y * groups.x * 64u + id.x;
    let size = textureDimensions(drawn);
    if pair * 2u >= size.x * size.y { return; }
    let a = drawn_at(pair * 2u);
    let b = drawn_at(pair * 2u + 1u);
    packed[pair * 3u] = pack2x16float(a.rg);
    packed[pair * 3u + 1u] = pack2x16float(vec2f(a.b, b.r));
    packed[pair * 3u + 2u] = pack2x16float(b.gb);
}
