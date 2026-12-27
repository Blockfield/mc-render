// Leaves only what the neural filter needs of every pixel, as half floats.
struct Pixel { lit: vec4f, plain: vec4f, albedo: vec4f, normal: vec4f, exact: vec4f }

@group(0) @binding(0) var<storage, read> pixels: array<Pixel>;
@group(0) @binding(1) var<storage, read_write> slim: array<vec2u>;

const LARGEST = 65000.0;

fn halves(v: vec3f) -> vec2u {
    let c = clamp(v, vec3f(-LARGEST), vec3f(LARGEST));
    return vec2u(pack2x16float(c.xy), pack2x16float(vec2f(c.z, 0.0)));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) place: vec3u) {
    let at = place.x;
    if at >= arrayLength(&pixels) { return; }
    let pixel = pixels[at];
    let share = 1.0 / pixel.exact.w;
    slim[at * 3u] = halves(pixel.exact.rgb * share);
    let looks = 1.0 / pixel.plain.w;
    slim[at * 3u + 1u] = halves(pixel.albedo.rgb * looks);
    slim[at * 3u + 2u] = halves(pixel.normal.rgb * looks);
}
