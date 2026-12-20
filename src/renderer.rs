//! Vanilla-accurate Minecraft 1.21.1 raytracer with Mojang LightTexture,
//! 4-corner smooth lighting & AO, 3D Fancy clouds, and adaptive 2x2 edge AA.

pub(crate) mod raster;
use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::assets::{
    AssetPack, BakedElement, BakedModel, BakedTri, CloudPattern, TexImage, Texel, TintKind,
};
use crate::math::{Aabb, Affine3x4, Mat3, floor_div16, safe_inv};
use crate::sky::{Environment, Sky};
use crate::world::{BlockDef, DisplayEntity, WorldScene, normal_to_face};

const MAX_RAY_DIST: f64 = 256.0;
const MAX_RAY_STEPS: usize = 450;
const MAX_OVERLAY_LAYERS: usize = 8;

/// Hard cap on one ray: above any survival-world AABB diagonal, so a camera
/// far outside the map still reaches it while a runaway ray cannot hang.
const MAX_RAY_DIST_HARD: f64 = 4096.0;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Camera {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    #[serde(default)]
    pub yaw: f64,
    #[serde(default)]
    pub pitch: f64,
    #[serde(default = "default_fov")]
    pub fov: f64,
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default, rename = "nightVision")]
    pub night_vision: bool,
    /// Client render distance in chunks (2..=32); the vanilla default 12
    /// when absent.
    #[serde(
        default,
        rename = "viewDistance",
        skip_serializing_if = "Option::is_none"
    )]
    pub view_distance: Option<u32>,
}

fn default_fov() -> f64 {
    75.0
}
fn default_width() -> u32 {
    1280
}
fn default_height() -> u32 {
    720
}

impl Camera {
    pub fn normalized(mut self) -> Self {
        if self.width == 0 {
            self.width = 1280;
        }
        if self.height == 0 {
            self.height = 720;
        }
        self.width = self.width.clamp(64, 3840);
        self.height = self.height.clamp(64, 2160);
        if !self.fov.is_finite() || self.fov <= 0.0 {
            self.fov = 75.0;
        }
        self.fov = self.fov.clamp(25.0, 120.0);
        self.pitch = self.pitch.clamp(-89.9, 89.9);
        self.view_distance = self.view_distance.map(|d| d.clamp(2, 32));
        self
    }

    /// Render distance in blocks, as the client's `renderDistance * 16`.
    pub fn view_blocks(&self) -> f64 {
        f64::from(
            self.view_distance
                .unwrap_or(DEFAULT_VIEW_CHUNKS)
                .clamp(2, 32)
                * 16,
        )
    }

    pub fn panorama(self) -> Self {
        let mut camera = self.normalized();
        camera.width &= !1;
        camera.height = camera.width / 2;
        camera
    }

    /// Normalized camera plus the basis vectors the renderer uses, for the
    /// pixel→ray echo in the worker response.
    pub fn basis_echo(self) -> (Camera, CameraBasisEcho) {
        let cam = self.normalized();
        let basis = CamBasis::from_camera(cam).echo(cam);
        (cam, basis)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Rgb {
    pub(crate) r: f32,
    pub(crate) g: f32,
    pub(crate) b: f32,
}

impl Rgb {
    #[inline]
    pub(crate) const fn new(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b }
    }

    #[inline]
    pub(crate) fn lerp(self, other: Self, t: f32) -> Self {
        let inv = 1.0 - t;
        Self {
            r: self.r * inv + other.r * t,
            g: self.g * inv + other.g * t,
            b: self.b * inv + other.b * t,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct RayMeta {
    block_id: u16,
    normal: i8,
    dist: f32,
}

/// Mojang `LightTexture.updateLightTexture` 16x16 sRGB LUT for daytime Overworld
/// (skyDarken = 0, brightness/gamma = 0.75 — matching typical Minecraft "Bright" setting).
fn minecraft_lightmap() -> &'static [[Rgb; 16]; 16] {
    static LUT: OnceLock<[[Rgb; 16]; 16]> = OnceLock::new();
    LUT.get_or_init(|| build_lightmap(&Sky::LEGACY))
}

/// The lightmap for a sky: the sky-light column is scaled and tinted by the time
/// of day and weather, the block-light row is not.
fn build_lightmap(sky_env: &Sky) -> [[Rgb; 16]; 16] {
    let mut lut = [[Rgb::default(); 16]; 16];
    let curve = |level: usize| -> f32 {
        let v = level as f32 / 15.0;
        v / (4.0 - 3.0 * v)
    };
    let not_gamma = |x: f32| -> f32 {
        let inv = 1.0 - x.clamp(0.0, 1.0);
        1.0 - inv * inv * inv * inv
    };
    // Brightness setting ~0.75 (between Default 0.5 and Bright 1.0).
    const GAMMA: f32 = 0.75;

    for (s, row) in lut.iter_mut().enumerate() {
        let sky = curve(s) * sky_env.light_scale;
        let (sky_r, sky_g, sky_b) = (
            sky * sky_env.light_tint.r,
            sky * sky_env.light_tint.g,
            sky * sky_env.light_tint.b,
        );
        for (b, cell) in row.iter_mut().enumerate() {
            let blk = curve(b);
            // Mojang LightTexture warm block-light curve.
            let br = blk;
            let bg = blk * ((blk * 0.6 + 0.4) * 0.6 + 0.4);
            let bb = blk * (blk * blk * 0.6 + 0.4);

            let mut r = (sky_r + br).min(1.0);
            let mut g = (sky_g + bg).min(1.0);
            let mut bl = (sky_b + bb).min(1.0);

            // Slight lift toward (0.75, 0.75, 0.75) by 0.04, then notGamma lerp.
            r = r * 0.96 + 0.75 * 0.04;
            g = g * 0.96 + 0.75 * 0.04;
            bl = bl * 0.96 + 0.75 * 0.04;

            r = (r * (1.0 - GAMMA) + not_gamma(r) * GAMMA).clamp(0.0, 1.0);
            g = (g * (1.0 - GAMMA) + not_gamma(g) * GAMMA).clamp(0.0, 1.0);
            bl = (bl * (1.0 - GAMMA) + not_gamma(bl) * GAMMA).clamp(0.0, 1.0);

            r = (r * 0.96 + 0.04).clamp(0.0, 1.0);
            g = (g * 0.96 + 0.04).clamp(0.0, 1.0);
            bl = (bl * 0.96 + 0.04).clamp(0.0, 1.0);

            *cell = Rgb::new(r, g, bl);
        }
    }
    lut
}

/// Night-vision lightmap: lifts dark interiors to a readable floor (`sky >= 13`)
/// while preserving Mojang directional face shading, warm block light, and vertex AO.
fn minecraft_night_vision_lightmap() -> &'static [[Rgb; 16]; 16] {
    static LUT: OnceLock<[[Rgb; 16]; 16]> = OnceLock::new();
    LUT.get_or_init(|| {
        let base = minecraft_lightmap();
        let mut lut = [[Rgb::default(); 16]; 16];
        for (s, row) in lut.iter_mut().enumerate() {
            let eff_s = s.max(13);
            for (b, cell) in row.iter_mut().enumerate() {
                *cell = base[eff_s][b];
            }
        }
        lut
    })
}

struct CamBasis {
    ox: f64,
    oy: f64,
    oz: f64,
    fx: f64,
    fy: f64,
    fz: f64,
    rx: f64,
    ry: f64,
    rz: f64,
    ux: f64,
    uy: f64,
    uz: f64,
    half_w: f64,
    half_h: f64,
}

impl CamBasis {
    fn from_camera(c: Camera) -> Self {
        let yaw = c.yaw.to_radians();
        let pitch = c.pitch.to_radians();
        let cos_p = pitch.cos();
        // Minecraft yaw/pitch: yaw=0 -> +Z (South), 90 -> -X (West), pitch>0 -> looking down.
        let fx = -yaw.sin() * cos_p;
        let fy = -pitch.sin();
        let fz = yaw.cos() * cos_p;
        // Horizontal right vector (gimbal-safe at pitch = +-90).
        let rx = -yaw.cos();
        let ry = 0.0;
        let rz = -yaw.sin();
        // Camera up = right x forward.
        let ux = ry * fz - rz * fy;
        let uy = rz * fx - rx * fz;
        let uz = rx * fy - ry * fx;
        let aspect = f64::from(c.width) / f64::from(c.height);
        let half_h = (c.fov.to_radians() * 0.5).tan();
        Self {
            ox: c.x,
            oy: c.y,
            oz: c.z,
            fx,
            fy,
            fz,
            rx,
            ry,
            rz,
            ux,
            uy,
            uz,
            half_w: half_h * aspect,
            half_h,
        }
    }

    #[inline]
    fn ray_dir(&self, u: f64, v: f64) -> (f64, f64, f64) {
        let x = self.fx + u * self.half_w * self.rx + v * self.half_h * self.ux;
        let y = self.fy + u * self.half_w * self.ry + v * self.half_h * self.uy;
        let z = self.fz + u * self.half_w * self.rz + v * self.half_h * self.uz;
        let len = (x * x + y * y + z * z).sqrt();
        if len < 1e-12 {
            (0.0, 0.0, 1.0)
        } else {
            let inv = 1.0 / len;
            (x * inv, y * inv, z * inv)
        }
    }

    fn echo(&self, cam: Camera) -> CameraBasisEcho {
        CameraBasisEcho {
            eye: [self.ox, self.oy, self.oz],
            forward: [self.fx, self.fy, self.fz],
            right: [self.rx, self.ry, self.rz],
            up: [self.ux, self.uy, self.uz],
            half_w: self.half_w,
            half_h: self.half_h,
            fov: cam.fov,
            width: cam.width,
            height: cam.height,
        }
    }
}

/// Camera parameters that turn an image pixel into a world-space ray, echoed
/// in the worker response so callers use exactly what was rendered (clamped
/// width/height/FOV/pitch):
/// `dir = normalize(forward + u*halfW*right + v*halfH*up)` with
/// `u = 2*(px+0.5)/width - 1`, `v = 1 - 2*(py+0.5)/height`.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraBasisEcho {
    pub eye: [f64; 3],
    pub forward: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub half_w: f64,
    pub half_h: f64,
    pub fov: f64,
    pub width: u32,
    pub height: u32,
}

/// The vanilla client's default render distance in chunks.
pub const DEFAULT_VIEW_CHUNKS: u32 = 12;

/// How far a shot draws from the eye: the client's render distance as a
/// cylinder around the eye, `max(|xz|, |y|) <= view`. A camera outside the
/// map adds its horizontal gap to the radius and its vertical gap to the
/// half-height, so it still sees the map.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reach {
    /// Cylinder radius and, less `vgap`, half-height, in blocks.
    pub(crate) h: f64,
    /// Vertical distance from the eye to the map's height range.
    pub(crate) vgap: f64,
    /// Render distance in blocks: the fog band is a tenth of it.
    pub(crate) view: f64,
}

impl Reach {
    /// Cylindrical distance of the point `t` along the direction `d`.
    #[inline]
    pub(crate) fn dist(&self, t: f64, d: [f64; 3]) -> f64 {
        (t * (d[0] * d[0] + d[2] * d[2]).sqrt()).max(t * d[1].abs() - self.vgap)
    }

    /// Farthest `t` along `d` still inside the cylinder.
    pub(crate) fn t_max(&self, d: [f64; 3]) -> f64 {
        let hxz = (d[0] * d[0] + d[2] * d[2]).sqrt();
        (self.h / hxz.max(1e-9)).min((self.h + self.vgap) / d[1].abs().max(1e-9))
    }

    /// Vanilla 1.21 terrain fog: smoothstep over the last tenth of the
    /// render distance (4 to 64 blocks) before the cylinder's edge.
    #[inline]
    pub(crate) fn fog(&self, surf: Rgb, fog: Rgb, dist: f64) -> Rgb {
        let start = self.h - (self.view / 10.0).clamp(4.0, 64.0);
        if dist <= start {
            return surf;
        }
        let f = ((dist - start) / (self.h - start)).clamp(0.0, 1.0) as f32;
        surf.lerp(fog, f * f * (3.0 - 2.0 * f))
    }
}

/// The [`Reach`] of an eye at `(ox, oy, oz)` with a `view`-block render distance.
pub(crate) fn view_reach(w: &WorldScene, ox: f64, oy: f64, oz: f64, view: f64) -> Reach {
    let vgap = if w.has_data {
        (f64::from(w.min_y) - oy)
            .max(oy - f64::from(w.max_y + 1))
            .max(0.0)
    } else {
        0.0
    };
    Reach {
        h: crate::world::horizontal_reach(w.horizontal_extent(), ox, oz, view),
        vgap,
        view,
    }
}

/// Max ray distance for a shot: the eye-to-far-corner distance of the world
/// AABB (the farthest any in-bounds ray can travel), capped hard so a camera
/// far outside the map still reaches it while a runaway ray cannot hang.
/// Never shorter than the old fixed cut for rays that stay in bounds.
fn max_ray_dist(w: &WorldScene, ox: f64, oy: f64, oz: f64) -> f64 {
    let mut far = 0.0f64;
    for &cx in &[f64::from(w.min_x), f64::from(w.max_x + 1)] {
        for &cy in &[f64::from(w.min_y), f64::from(w.max_y + 1)] {
            for &cz in &[f64::from(w.min_z), f64::from(w.max_z + 1)] {
                let d = ((cx - ox).powi(2) + (cy - oy).powi(2) + (cz - oz).powi(2)).sqrt();
                far = far.max(d);
            }
        }
    }
    far.clamp(MAX_RAY_DIST, MAX_RAY_DIST_HARD)
}

/// Background mode for world and studio previews.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Backdrop {
    #[default]
    World,
    Studio,
}

/// Renders `scene` from `camera` into an encoded PNG byte buffer (legacy daytime sky).
pub fn render_png(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    camera: Camera,
) -> Result<Vec<u8>, String> {
    render_png_env(scene, assets, camera, Environment::default())
}

/// Like [`render_png`], with the requested time of day and weather.
pub fn render_png_env(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    camera: Camera,
    env: Environment,
) -> Result<Vec<u8>, String> {
    render_png_with_overlay_warnings(scene, assets, camera, env, 0., false).map(|(png, _)| png)
}

/// Renders `scene` from `camera` into raw RGB8 pixels using either the world sky or a neutral studio backdrop.
pub fn render_rgb_with_backdrop(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    camera: Camera,
    env: Environment,
    backdrop: Backdrop,
) -> (Camera, Vec<u8>) {
    let (cam, rgb, _, _) =
        render_rgb_internal(scene, assets, camera, env, 0., false, backdrop, false);
    (cam, rgb)
}

/// Renders `scene` from `camera` into raw RGB8 pixels and a matching camera-space inverse-depth
/// (`1.0 / cz`, `0.0` for sky) buffer for compositing external meshes with exact occlusion.
pub fn render_rgb_depth_with_backdrop(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    camera: Camera,
    env: Environment,
    backdrop: Backdrop,
) -> (Camera, Vec<u8>, Vec<f32>) {
    let (cam, rgb, depth, _) =
        render_rgb_internal(scene, assets, camera, env, 0., false, backdrop, true);
    (cam, rgb, depth)
}

/// A 2:1 equirectangular sphere. Longitude zero faces camera yaw, latitude zero is level.
pub fn render_panorama(
    scene: &std::sync::Arc<WorldScene>,
    assets: Option<&AssetPack>,
    camera: Camera,
    env: Environment,
) -> Result<Vec<u8>, String> {
    let cam = camera.panorama();
    if let Some(png) = raster::Cache::default().render(scene, assets, cam, env, 0., true) {
        return png;
    }
    render_png_with_overlay_warnings(scene, assets, cam, env, 0., true).map(|(png, _)| png)
}

fn sphere_direction(yaw: f64, u: f64, v: f64) -> (f64, f64, f64) {
    let (sin, cos) = (yaw.to_radians() + u * std::f64::consts::PI).sin_cos();
    let (up, horizontal) = (v * std::f64::consts::FRAC_PI_2).sin_cos();
    (-sin * horizontal, up, cos * horizontal)
}

pub(crate) fn render_png_with_overlay_warnings(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    camera: Camera,
    env: Environment,
    distance: f64,
    panorama: bool,
) -> Result<(Vec<u8>, usize), String> {
    let (cam, rgb, dropped) =
        render_rgb_with_overlay_warnings(scene, assets, camera, env, distance, panorama);
    Ok((encode_png(cam, &rgb)?, dropped))
}

/// Raw RGB8 rows of the frame, the camera they were rendered for, and dropped overlay layers.
pub(crate) fn render_rgb_with_overlay_warnings(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    camera: Camera,
    env: Environment,
    distance: f64,
    panorama: bool,
) -> (Camera, Vec<u8>, usize) {
    let (cam, rgb, _, dropped) = render_rgb_internal(
        scene,
        assets,
        camera,
        env,
        distance,
        panorama,
        Backdrop::World,
        false,
    );
    (cam, rgb, dropped)
}

#[allow(clippy::too_many_arguments)]
fn render_rgb_internal(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    camera: Camera,
    env: Environment,
    distance: f64,
    panorama: bool,
    backdrop: Backdrop,
    want_depth: bool,
) -> (Camera, Vec<u8>, Vec<f32>, usize) {
    let cam = if panorama {
        camera.panorama()
    } else {
        camera.normalized()
    };
    let w = cam.width as usize;
    let h = cam.height as usize;
    let cb = CamBasis::from_camera(cam);
    let cam_rot = (cam.yaw, cam.pitch);
    let studio = backdrop == Backdrop::Studio;
    let sky = SkyCtx {
        distance,
        view: if studio {
            cam.view_blocks().max(512.0)
        } else {
            cam.view_blocks()
        },
        clouds: if studio {
            None
        } else {
            assets.and_then(|a| a.clouds.as_ref())
        },
        sky: if studio { Sky::LEGACY } else { env.sky() },
        studio,
    };
    // Night vision ignores the time of day: it lifts the sky light to a fixed floor.
    let timed_lut;
    let lut = if cam.night_vision {
        minecraft_night_vision_lightmap()
    } else if sky.sky.is_legacy() {
        minecraft_lightmap()
    } else {
        timed_lut = build_lightmap(&sky.sky);
        &timed_lut
    };

    let sample = |u, v, dropped: &mut usize| {
        let (dx, dy, dz) = if panorama {
            sphere_direction(cam.yaw, u, v)
        } else {
            cb.ray_dir(u, v)
        };
        trace_ray(
            scene, &sky, lut, cam_rot, cb.ox, cb.oy, cb.oz, dx, dy, dz, dropped,
        )
    };

    // Pass 1: primary pixel-center rays in parallel across scanlines.
    let mut colors = vec![Rgb::default(); w * h];
    let mut metas = vec![RayMeta::default(); w * h];

    let primary_drops: usize = colors
        .par_chunks_mut(w)
        .zip(metas.par_chunks_mut(w))
        .enumerate()
        .map(|(py, (col_row, meta_row))| {
            let v = 1.0 - 2.0 * (py as f64 + 0.5) / h as f64;
            let mut dropped = 0;
            for px in 0..w {
                let u = 2.0 * (px as f64 + 0.5) / w as f64 - 1.0;
                let (c, m) = sample(u, v, &mut dropped);
                col_row[px] = c;
                meta_row[px] = m;
            }
            dropped
        })
        .sum();

    // Pass 2: adaptive 2x2 supersampling on geometric / luminance edges, writing RGB8 directly.
    let mut rgba = vec![0u8; w * h * 3];
    const OFFSETS: [(f64, f64); 3] = [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25)];

    let aa_drops: usize = rgba
        .par_chunks_mut(w * 3)
        .enumerate()
        .map(|(py, out_row)| {
            let row_off = py * w;
            let mut dropped = 0;
            for px in 0..w {
                let idx = row_off + px;
                let mut c = colors[idx];
                if is_edge_pixel(&colors, &metas, w, h, px, py) {
                    let mut r = c.r;
                    let mut g = c.g;
                    let mut b = c.b;
                    for &(ox, oy) in &OFFSETS {
                        let u = 2.0 * (px as f64 + 0.5 + ox) / w as f64 - 1.0;
                        let v = 1.0 - 2.0 * (py as f64 + 0.5 + oy) / h as f64;
                        let (sc, _) = sample(u, v, &mut dropped);
                        r += sc.r;
                        g += sc.g;
                        b += sc.b;
                    }
                    c = Rgb::new(r * 0.25, g * 0.25, b * 0.25);
                }
                let p = px * 3;
                out_row[p] = to_u8(c.r);
                out_row[p + 1] = to_u8(c.g);
                out_row[p + 2] = to_u8(c.b);
            }
            dropped
        })
        .sum();

    let inv_z = if want_depth {
        let mut depth = vec![0.0f32; w * h];
        depth.par_chunks_mut(w).enumerate().for_each(|(py, drow)| {
            let v = 1.0 - 2.0 * (py as f64 + 0.5) / h as f64;
            let vy_sq = (v * cb.half_h) * (v * cb.half_h);
            let row_off = py * w;
            for (px, slot) in drow.iter_mut().enumerate() {
                let dist = metas[row_off + px].dist;
                if dist > 0.0 {
                    let u = 2.0 * (px as f64 + 0.5) / w as f64 - 1.0;
                    let ux = u * cb.half_w;
                    let cos_theta = 1.0 / (1.0 + ux * ux + vy_sq).sqrt();
                    let cz = f64::from(dist) * cos_theta;
                    if cz > 1e-6 {
                        *slot = (1.0 / cz) as f32;
                    }
                }
            }
        });
        depth
    } else {
        Vec::new()
    };

    (cam, rgba, inv_z, primary_drops + aa_drops)
}

pub(crate) fn encode_png(cam: Camera, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(cam.width as usize * cam.height as usize / 2);
    {
        let mut enc = png::Encoder::new(&mut out, cam.width, cam.height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc.write_header().map_err(|e| format!("png header: {e}"))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| format!("png encode: {e}"))?;
    }
    Ok(out)
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn is_edge_pixel(
    colors: &[Rgb],
    metas: &[RayMeta],
    w: usize,
    h: usize,
    px: usize,
    py: usize,
) -> bool {
    let idx = py * w + px;
    let m = metas[idx];
    let c = colors[idx];
    let luma = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
    let neighbors = [
        (px.wrapping_sub(1), py),
        (px + 1, py),
        (px, py.wrapping_sub(1)),
        (px, py + 1),
    ];
    for (nx, ny) in neighbors {
        if nx >= w || ny >= h {
            continue;
        }
        let ni = ny * w + nx;
        let nm = metas[ni];
        if nm.block_id != m.block_id || nm.normal != m.normal {
            return true;
        }
        if (nm.dist - m.dist).abs() > 0.75 {
            return true;
        }
        let nc = colors[ni];
        let nl = 0.299 * nc.r + 0.587 * nc.g + 0.114 * nc.b;
        if (nl - luma).abs() > 0.12 {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, Default)]
struct ModelHit {
    hit: bool,
    t: f64,
    nx: f64,
    ny: f64,
    nz: f64,
    in_x: i32,
    in_y: i32,
    in_z: i32,
    u: f32,
    v: f32,
    sample: Texel,
    tint_index: Option<i32>,
    shade: bool,
    translucent: bool,
    emissive: bool,
    /// Dynamic tint (`TintKind::is_dynamic`): resolved per block in `shade_hit`.
    tint_kind: TintKind,
    /// Block/item display face: lit like an entity, not like a world block.
    entity_light: bool,
}

/// Clouds and the resolved sky of one render.
struct SkyCtx<'a> {
    distance: f64,
    /// Render distance in blocks ([`Camera::view_blocks`]).
    view: f64,
    clouds: Option<&'a CloudPattern>,
    sky: Sky,
    studio: bool,
}

#[allow(clippy::too_many_arguments)]
fn trace_ray(
    w: &WorldScene,
    sky_ctx: &SkyCtx,
    lut: &[[Rgb; 16]; 16],
    cam_rot: (f64, f64),
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    overlay_layers_dropped: &mut usize,
) -> (Rgb, RayMeta) {
    let sky = eval_sky(sky_ctx, ox, oy, oz, dx, dy, dz);
    let fog = if sky_ctx.studio {
        Rgb::new(0.86, 0.88, 0.91)
    } else {
        sky_ctx.sky.fog_color(sky_ctx.view)
    };
    if !w.has_data {
        return (sky, RayMeta::default());
    }

    let inv_x = safe_inv(dx);
    let inv_y = safe_inv(dy);
    let inv_z = safe_inv(dz);
    let Some((t_start, t_end_raw)) = clip_world_bounds(w, ox, oy, oz, inv_x, inv_y, inv_z) else {
        return (sky, RayMeta::default());
    };
    let reach = view_reach(w, ox, oy, oz, sky_ctx.view);
    let dir = [dx, dy, dz];
    let t_end = t_end_raw
        .min(max_ray_dist(w, ox, oy, oz))
        .min(reach.t_max(dir));
    if t_start > t_end {
        return (sky, RayMeta::default());
    }

    let eps = 1e-4;
    let (sx, sy, sz) = (
        ox + dx * (t_start + eps),
        oy + dy * (t_start + eps),
        oz + dz * (t_start + eps),
    );
    let mut vx = sx.floor() as i32;
    let mut vy = sy.floor() as i32;
    let mut vz = sz.floor() as i32;

    let step_x = if dx >= 0.0 { 1 } else { -1 };
    let step_y = if dy >= 0.0 { 1 } else { -1 };
    let step_z = if dz >= 0.0 { 1 } else { -1 };

    let mut t_max_x = next_boundary(ox, dx, inv_x, vx, step_x);
    let mut t_max_y = next_boundary(oy, dy, inv_y, vy, step_y);
    let mut t_max_z = next_boundary(oz, dz, inv_z, vz, step_z);
    let t_delta_x = inv_x.abs();
    let t_delta_y = inv_y.abs();
    let t_delta_z = inv_z.abs();

    let mut t_cur = t_start;
    let (mut enter_nx, mut enter_ny, mut enter_nz) = if t_start > 0.0 {
        world_entry_normal(w, sx, sy, sz)
    } else {
        (0, 0, 0)
    };

    // Near plane: the eye voxel is never sampled, so a camera inside a
    // solid block sees its neighbours instead of one stretched texture.
    // (An eye voxel of air renders the same with or without the skip.)
    if t_start <= 0.0 {
        if t_max_x <= t_max_y && t_max_x <= t_max_z {
            t_cur = t_max_x;
            t_max_x += t_delta_x;
            vx += step_x;
            enter_nx = -step_x;
            enter_ny = 0;
            enter_nz = 0;
        } else if t_max_y <= t_max_z {
            t_cur = t_max_y;
            t_max_y += t_delta_y;
            vy += step_y;
            enter_nx = 0;
            enter_ny = -step_y;
            enter_nz = 0;
        } else {
            t_cur = t_max_z;
            t_max_z += t_delta_z;
            vz += step_z;
            enter_nx = 0;
            enter_ny = 0;
            enter_nz = -step_z;
        }
    }

    let mut accum = Rgb::default();
    let mut transmittance = 1.0f32;
    // A display plane on a voxel boundary is seen from both voxels: a
    // translucent display hit must not be blended twice.
    let mut disp_t_min = 0.0f64;
    let mut first_meta = RayMeta::default();
    let mut have_meta = false;

    let mut last_chunk_key = (i32::MIN, i32::MIN);
    let mut last_chunk: Option<&crate::world::ChunkData> = None;

    for _ in 0..MAX_RAY_STEPS {
        if t_cur > t_end || transmittance < 0.02 {
            break;
        }
        let t_next = t_max_x.min(t_max_y).min(t_max_z).min(t_end);

        // Jump over empty space (64-block cubes, sections, 4x4x4 bricks) in one step.
        let span = w.accel.empty_span(vx, vy, vz);
        if span > 0 {
            let cell = |v: i32| v.div_euclid(span) * span;
            let (bx, by, bz) = (cell(vx), cell(vy), cell(vz));
            let exit = |o: f64, inv: f64, b: i32, step: i32| {
                let edge = if step > 0 { b + span } else { b };
                (f64::from(edge) - o) * inv
            };
            let tx = exit(ox, inv_x, bx, step_x);
            let ty = exit(oy, inv_y, by, step_y);
            let tz = exit(oz, inv_z, bz, step_z);
            let t_exit = tx.min(ty).min(tz);
            if t_exit > t_end {
                break;
            }
            let inside =
                |o: f64, d: f64, b: i32| ((o + d * t_exit).floor() as i32).clamp(b, b + span - 1);
            vx = inside(ox, dx, bx);
            vy = inside(oy, dy, by);
            vz = inside(oz, dz, bz);
            (enter_nx, enter_ny, enter_nz) = (0, 0, 0);
            if tx <= ty && tx <= tz {
                vx = if step_x > 0 { bx + span } else { bx - 1 };
                enter_nx = -step_x;
            } else if ty <= tz {
                vy = if step_y > 0 { by + span } else { by - 1 };
                enter_ny = -step_y;
            } else {
                vz = if step_z > 0 { bz + span } else { bz - 1 };
                enter_nz = -step_z;
            }
            t_cur = t_exit;
            t_max_x = next_boundary(ox, dx, inv_x, vx, step_x);
            t_max_y = next_boundary(oy, dy, inv_y, vy, step_y);
            t_max_z = next_boundary(oz, dz, inv_z, vz, step_z);
            continue;
        }
        let ck = (floor_div16(vx), floor_div16(vz));
        if ck != last_chunk_key {
            last_chunk_key = ck;
            last_chunk = w.chunks.get(&ck);
        }
        let cy = floor_div16(vy);

        if let Some(ch) = last_chunk {
            // Check block_display entities overlapping this chunk within [t_cur, t_next].
            let mut disp_hit = ModelHit {
                t: t_next + 1.0,
                ..Default::default()
            };
            let mut disp_bright: Option<(u8, u8)> = None;
            let mut disp_anchor: Option<[f64; 3]> = None;
            if !ch.displays.is_empty() {
                for de in &ch.displays {
                    if de.see_through {
                        continue; // composited over everything in the overlay pass below
                    }
                    if !in_view_range(de, ox, oy, oz, sky_ctx.distance) {
                        continue; // past view_range * 64 blocks: the client culls it
                    }
                    if !de.bounds.hit_ray(
                        ox,
                        oy,
                        oz,
                        inv_x,
                        inv_y,
                        inv_z,
                        t_cur.max(disp_t_min),
                        disp_hit.t.min(t_next),
                    ) {
                        continue;
                    }
                    let h = intersect_display(
                        de,
                        cam_rot,
                        ox,
                        oy,
                        oz,
                        dx,
                        dy,
                        dz,
                        t_cur.max(disp_t_min),
                        disp_hit.t.min(t_next),
                    );
                    if h.hit && h.t < disp_hit.t {
                        disp_hit = h;
                        disp_bright = de.brightness_override;
                        disp_anchor = Some(de.anchor);
                    }
                }
            }

            let id = ch
                .sections
                .get(&cy)
                .map(|sec| {
                    sec.block_at(
                        (vx - ck.0 * 16) as usize,
                        (vy - cy * 16) as usize,
                        (vz - ck.1 * 16) as usize,
                    )
                })
                .unwrap_or(0);

            let mut voxel_hits: [ModelHit; 2] = [ModelHit::default(), ModelHit::default()];
            let mut n_voxel = 0usize;
            if id != 0 && !ch.replaced_blocks.contains(&(vx, vy, vz)) {
                let def = &w.defs[id as usize];
                let model = def.model_at(vx, vy, vz);
                let cull_mask = block_cull_mask(w, def, model, vx, vy, vz, id);
                if cull_mask & 0x3f != 0x3f {
                    let lox = ox - f64::from(vx);
                    let loy = oy - f64::from(vy);
                    let loz = oz - f64::from(vz);
                    let model_hit = match model {
                        Some(m) => {
                            if m.is_water && w.defs[w.block_id_at(vx, vy + 1, vz) as usize].is_water
                            {
                                intersect_full_water(
                                    m, lox, loy, loz, dx, dy, dz, t_cur, enter_nx, enter_ny,
                                    enter_nz, cull_mask,
                                )
                            } else {
                                intersect_baked_model(
                                    m, lox, loy, loz, dx, dy, dz, inv_x, inv_y, inv_z, t_cur,
                                    t_next, true, enter_nx, enter_ny, enter_nz, cull_mask,
                                )
                            }
                        }
                        None if !def.fluid_only && !def.first_invisible => intersect_fallback_cube(
                            def, lox, loy, loz, dx, dy, dz, t_cur, enter_nx, enter_ny, enter_nz,
                            cull_mask,
                        ),
                        None => ModelHit::default(),
                    };
                    if model_hit.hit {
                        voxel_hits[0] = model_hit;
                        n_voxel = 1;
                    }
                    // Waterlogged blocks draw the host model and the fluid in one cell.
                    if let Some(fluid) = &def.fluid
                        && let h = intersect_fluid(
                            w, vx, vy, vz, fluid, lox, loy, loz, dx, dy, dz, inv_x, inv_y, inv_z,
                            t_cur, t_next,
                        )
                        && h.hit
                    {
                        voxel_hits[n_voxel] = h;
                        n_voxel += 1;
                    }
                    if n_voxel == 2 && voxel_hits[1].t < voxel_hits[0].t {
                        voxel_hits.swap(0, 1);
                    }
                }
            }

            // Geometry protruding from neighbouring blocks (tall doors, wire, teeth) reaches
            // into this voxel, which may itself be air; the neighbour's own pass stops at
            // its voxel boundary.
            if let Some(refs) = w.overhang_index.get(&(vx, vy, vz)) {
                let mut over = ModelHit::default();
                for &(bx, by, bz) in refs {
                    if bx == vx && by == vy && bz == vz {
                        continue;
                    }
                    let nid = w.block_id_at(bx, by, bz);
                    if nid == 0 {
                        continue;
                    }
                    let ndef = &w.defs[nid as usize];
                    let Some(nm) = ndef.model_at(bx, by, bz) else {
                        continue;
                    };
                    if nm.invisible {
                        continue;
                    }
                    let nmask = block_cull_mask(w, ndef, Some(nm), bx, by, bz, nid);
                    let h = intersect_baked_model(
                        nm,
                        ox - f64::from(bx),
                        oy - f64::from(by),
                        oz - f64::from(bz),
                        dx,
                        dy,
                        dz,
                        inv_x,
                        inv_y,
                        inv_z,
                        t_cur,
                        t_next,
                        false,
                        0,
                        0,
                        0,
                        nmask,
                    );
                    if h.hit && (!over.hit || h.t < over.t) {
                        over = h;
                    }
                }
                if over.hit {
                    if n_voxel < 2 {
                        voxel_hits[n_voxel] = over;
                        n_voxel += 1;
                    } else if over.t < voxel_hits[1].t {
                        voxel_hits[1] = over;
                    }
                    if n_voxel == 2 && voxel_hits[1].t < voxel_hits[0].t {
                        voxel_hits.swap(0, 1);
                    }
                }
            }

            // Blend nearer-first: display plane vs up to two voxel hits in this cell.
            let mut plane: [(ModelHit, bool); 3] = [Default::default(); 3];
            let mut n_plane = 0usize;
            for hit in voxel_hits.iter().take(n_voxel) {
                plane[n_plane] = (*hit, false);
                n_plane += 1;
            }
            if disp_hit.hit {
                plane[n_plane] = (disp_hit, true);
                n_plane += 1;
            }
            plane[..n_plane].sort_by(|a, b| {
                a.0.t
                    .partial_cmp(&b.0.t)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            for (chosen, is_disp) in plane.iter().take(n_plane) {
                let (chosen, is_disp) = (*chosen, *is_disp);
                let hx = ox + dx * chosen.t;
                let hy = oy + dy * chosen.t;
                let hz = oz + dz * chosen.t;
                if !have_meta {
                    first_meta = RayMeta {
                        block_id: if is_disp { 65534 } else { id },
                        normal: (chosen.in_x + 3 * chosen.in_y + 9 * chosen.in_z) as i8,
                        dist: chosen.t as f32,
                    };
                    have_meta = true;
                }
                let use_ao = !is_disp && w.defs[id as usize].opaque;
                let col = shade_hit(
                    w,
                    lut,
                    vx,
                    vy,
                    vz,
                    &chosen,
                    use_ao,
                    if is_disp { disp_bright } else { None },
                    if is_disp { disp_anchor } else { None },
                    hx,
                    hy,
                    hz,
                );
                let col = reach.fog(col, fog, reach.dist(chosen.t, dir));
                let alpha = if chosen.translucent {
                    let alpha = f32::from(chosen.sample.a) / 255.0;
                    if is_disp {
                        alpha
                    } else {
                        alpha.clamp(0.18, 0.92)
                    }
                } else {
                    1.0
                };
                if alpha >= 1.0 {
                    accum.r += transmittance * col.r;
                    accum.g += transmittance * col.g;
                    accum.b += transmittance * col.b;
                    transmittance = 0.0;
                    break;
                }
                accum.r += transmittance * alpha * col.r;
                accum.g += transmittance * alpha * col.g;
                accum.b += transmittance * alpha * col.b;
                transmittance *= 1.0 - alpha;
                if transmittance < 0.02 {
                    transmittance = 0.0;
                    break;
                }
                if is_disp {
                    disp_t_min = chosen.t + 1e-6;
                }
            }
            if transmittance <= 0.0 {
                break;
            }
        }

        // Advance DDA to next voxel.
        if t_max_x <= t_max_y && t_max_x <= t_max_z {
            t_cur = t_max_x;
            t_max_x += t_delta_x;
            vx += step_x;
            enter_nx = -step_x;
            enter_ny = 0;
            enter_nz = 0;
        } else if t_max_y <= t_max_z {
            t_cur = t_max_y;
            t_max_y += t_delta_y;
            vy += step_y;
            enter_nx = 0;
            enter_ny = -step_y;
            enter_nz = 0;
        } else {
            t_cur = t_max_z;
            t_max_z += t_delta_z;
            vz += step_z;
            enter_nx = 0;
            enter_ny = 0;
            enter_nz = -step_z;
        }
    }

    if transmittance > 0.0 {
        accum.r += transmittance * sky.r;
        accum.g += transmittance * sky.g;
        accum.b += transmittance * sky.b;
    }
    if !w.overlays.is_empty() {
        let mut hits = [(ModelHit::default(), None, None); MAX_OVERLAY_LAYERS];
        let mut len = 0;
        for de in &w.overlays {
            if !in_view_range(de, ox, oy, oz, sky_ctx.distance) {
                continue; // past view_range * 64 blocks: the client culls it
            }
            if !de
                .bounds
                .hit_ray(ox, oy, oz, inv_x, inv_y, inv_z, 0.0, t_end)
            {
                continue;
            }
            let h = intersect_display(de, cam_rot, ox, oy, oz, dx, dy, dz, 0.0, t_end);
            if !h.hit {
                continue;
            }
            // Keep the nearest layers. Equal-depth layers paint in scene order.
            let index = hits[..len].partition_point(|(other, _, _)| other.t < h.t);
            if len == MAX_OVERLAY_LAYERS {
                *overlay_layers_dropped += 1;
                if index == len {
                    continue;
                }
            } else {
                len += 1;
            }
            hits.copy_within(index..len - 1, index + 1);
            hits[index] = (h, de.brightness_override, Some(de.anchor));
        }

        // See-through text ignores world depth. Composite far to near over the frame.
        for (h, bright, anchor) in hits[..len].iter().rev() {
            let hx = ox + dx * h.t;
            let hy = oy + dy * h.t;
            let hz = oz + dz * h.t;
            let col = shade_hit(
                w,
                lut,
                hx.floor() as i32,
                hy.floor() as i32,
                hz.floor() as i32,
                h,
                false,
                *bright,
                *anchor,
                hx,
                hy,
                hz,
            );
            let col = reach.fog(col, fog, reach.dist(h.t, dir));
            let alpha = if h.translucent {
                f32::from(h.sample.a) / 255.0
            } else {
                1.0
            };
            accum = accum.lerp(col, alpha);
        }
    }
    (accum, first_meta)
}

/// Faces of the block at `(vx, vy, vz)` that are not drawn: low six bits hide whole
/// faces by direction (same-block neighbours of translucent blocks), the next six
/// bits mark directions with a full opaque neighbour, which hide faces whose
/// `cullface` points there.
#[inline]
fn block_cull_mask(
    w: &WorldScene,
    def: &BlockDef,
    model: Option<&std::sync::Arc<crate::assets::BakedModel>>,
    vx: i32,
    vy: i32,
    vz: i32,
    id: u16,
) -> u16 {
    let mut mask = if def.cull_same_neighbor {
        u16::from(compute_cull_mask(w, vx, vy, vz, id, def.is_water))
    } else {
        0
    };
    if let Some(dirs) = model.map(|m| m.cullface_dirs).filter(|&d| d != 0) {
        mask |= opaque_neighbor_mask(w, vx, vy, vz, dirs) << 6;
    } else if model.is_none() {
        mask |= opaque_neighbor_mask(w, vx, vy, vz, 63) << 6;
    }
    mask
}

/// Bit per direction (`FACE_*`) whose neighbouring cell is a full opaque block,
/// restricted to `dirs`.
#[inline]
fn opaque_neighbor_mask(w: &WorldScene, vx: i32, vy: i32, vz: i32, dirs: u8) -> u16 {
    const DIRS: [(i32, i32, i32); 6] = [
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
        (-1, 0, 0),
        (1, 0, 0),
    ];
    let mut mask = 0;
    for (bit, (dx, dy, dz)) in DIRS.into_iter().enumerate() {
        if (dirs & (1 << bit)) == 0 {
            continue;
        }
        if w.is_opaque_at(vx + dx, vy + dy, vz + dz) {
            mask |= 1 << bit;
        }
    }
    mask
}

#[inline]
fn compute_cull_mask(w: &WorldScene, vx: i32, vy: i32, vz: i32, id: u16, is_water: bool) -> u8 {
    let same = |nx: i32, ny: i32, nz: i32| -> bool {
        let nid = w.block_id_at(nx, ny, nz);
        nid == id || (is_water && w.defs[nid as usize].is_water)
    };
    let mut mask = 0u8;
    if same(vx, vy - 1, vz) {
        mask |= 1 << 0; // FACE_DOWN
    }
    if same(vx, vy + 1, vz) {
        mask |= 1 << 1; // FACE_UP
    }
    if same(vx, vy, vz - 1) {
        mask |= 1 << 2; // FACE_NORTH
    }
    if same(vx, vy, vz + 1) {
        mask |= 1 << 3; // FACE_SOUTH
    }
    if same(vx - 1, vy, vz) {
        mask |= 1 << 4; // FACE_WEST
    }
    if same(vx + 1, vy, vz) {
        mask |= 1 << 5; // FACE_EAST
    }
    mask
}

/// The face's `cullface` direction has a full opaque neighbour.
#[inline]
fn face_culled(f: &crate::assets::BakedFace, cull_mask: u16) -> bool {
    f.cullface
        .is_some_and(|dir| cull_mask & (1 << (6 + u16::from(dir))) != 0)
}

#[inline]
fn face_sample(
    f: &crate::assets::BakedFace,
    fi: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    b: &Aabb,
) -> Texel {
    if f.tint_kind.is_dynamic() {
        // Biome/state tints are resolved per block in shade_hit, not baked.
        f.sample_raw(fi, lx, ly, lz, b)
    } else {
        f.sample(fi, lx, ly, lz, b)
    }
}

#[allow(clippy::too_many_arguments)]
fn intersect_full_water(
    m: &BakedModel,
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    t_enter: f64,
    enter_nx: i32,
    enter_ny: i32,
    enter_nz: i32,
    cull_mask: u16,
) -> ModelHit {
    let (nx, ny, nz) = if enter_nx == 0 && enter_ny == 0 && enter_nz == 0 {
        dominant_axis_normal(-dx, -dy, -dz)
    } else {
        (enter_nx, enter_ny, enter_nz)
    };
    let fi = normal_to_face(nx, ny, nz);
    if (cull_mask & (1 << fi)) != 0 {
        return ModelHit::default();
    }
    let f = &m.elements[0].faces[fi];
    let (lx, ly, lz) = (ox + dx * t_enter, oy + dy * t_enter, oz + dz * t_enter);
    let px = face_sample(f, fi, lx, ly, lz, &Aabb::UNIT);
    let (u, v) = face_uv(lx, ly, lz, nx, ny, nz);
    ModelHit {
        hit: true,
        t: t_enter,
        nx: f64::from(nx),
        ny: f64::from(ny),
        nz: f64::from(nz),
        in_x: nx,
        in_y: ny,
        in_z: nz,
        u,
        v,
        sample: px,
        tint_index: None,
        shade: f.shade,
        translucent: true,
        emissive: f.emissive,
        tint_kind: f.tint_kind,
        entity_light: false,
    }
}

/// LiquidBlockRenderer gives source-height columns ten times the weight of
/// lower levels. Air contributes zero, solid cells are excluded.
fn fluid_corner(center: f64, a: f64, b: f64, diagonal: impl FnOnce() -> f64) -> f64 {
    if a == 1.0 || b == 1.0 {
        return 1.0;
    }
    let opposite = if a > 0.0 || b > 0.0 { diagonal() } else { -1.0 };
    if opposite == 1.0 {
        return 1.0;
    }
    let mut sum = 0.0;
    let mut total = 0.0;
    for h in [center, a, b, opposite] {
        if h >= 0.0 {
            let weight = if h >= 0.8 { 10.0 } else { 1.0 };
            sum += weight * h;
            total += weight;
        }
    }
    sum / total
}

#[allow(clippy::too_many_arguments)]
fn intersect_fluid(
    w: &WorldScene,
    vx: i32,
    vy: i32,
    vz: i32,
    fluid: &crate::world::FluidDef,
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    inv_x: f64,
    inv_y: f64,
    inv_z: f64,
    t_min: f64,
    t_max: f64,
) -> ModelHit {
    let at = |x, y, z| &w.defs[w.block_id_at(vx + x, vy + y, vz + z) as usize];
    let same = |def: &BlockDef| def.fluid.as_ref().is_some_and(|f| f.lava == fluid.lava);
    let capped = same(at(0, 1, 0));
    let height = |x, z| {
        let def = at(x, 0, z);
        if let Some(f) = def.fluid.as_ref().filter(|f| f.lava == fluid.lava) {
            if capped || same(at(x, 1, z)) {
                1.0
            } else {
                f.own_height()
            }
        } else if def.solid {
            -1.0
        } else {
            0.0
        }
    };
    let (north, south, west, east) = (height(0, -1), height(0, 1), height(-1, 0), height(1, 0));
    let [nw, ne, sw, se] = if capped {
        [1.0; 4]
    } else {
        let h = fluid.own_height();
        [
            fluid_corner(h, north, west, || height(-1, -1)),
            fluid_corner(h, north, east, || height(1, -1)),
            fluid_corner(h, south, west, || height(-1, 1)),
            fluid_corner(h, south, east, || height(1, 1)),
        ]
    };

    // The DDA already clips the ray to the unit voxel. Include both ends
    // so a hit on a shared edge survives rounding in either cell.
    const EPS: f64 = 1e-7;
    let mut best = ModelHit::default();
    let mut hit = |t: f64, (nx, ny, nz): (i32, i32, i32), tex: &TexImage, u: f64, v: f64| {
        if best.hit && t >= best.t {
            return;
        }
        let (u, v) = (u as f32, v as f32);
        let sample = tex.sample(u, v);
        if sample.a <= 12 {
            return;
        }
        best = ModelHit {
            hit: true,
            t,
            nx: f64::from(nx),
            ny: f64::from(ny),
            nz: f64::from(nz),
            in_x: nx,
            in_y: ny,
            in_z: nz,
            u,
            v,
            sample,
            shade: !fluid.lava,
            translucent: !fluid.lava,
            emissive: fluid.lava,
            tint_kind: if fluid.lava {
                TintKind::None
            } else {
                TintKind::Water
            },
            ..Default::default()
        };
    };
    let range = t_min - EPS..=t_max + EPS;
    let still = &fluid.textures.still;
    let flow = &fluid.textures.flow;
    if !capped {
        // Two planes y = nw + ax*x + az*z share the NW-SE diagonal.
        for (ax, az, east_half) in [(ne - nw, se - ne, true), (se - sw, sw - nw, false)] {
            let t = (nw + ax * ox + az * oz - oy) / (dy - ax * dx - az * dz);
            if !range.contains(&t) {
                continue;
            }
            let (x, z) = (ox + t * dx, oz + t * dz);
            if (east_half && x + EPS < z) || (!east_half && z + EPS < x) {
                continue;
            }
            // Flow depends on neighbouring levels before corner smoothing.
            // A spill into a lower cell adds a full source height to the drop.
            let drop_to = |x, z| {
                let neighbor = at(x, 0, z);
                if let Some(f) = &neighbor.fluid {
                    if f.lava == fluid.lava {
                        return fluid.own_height() - f.own_height();
                    }
                } else if !neighbor.solid
                    && let Some(f) = &at(x, -1, z).fluid
                    && f.lava == fluid.lava
                {
                    return fluid.own_height() + 8.0 / 9.0 - f.own_height();
                }
                0.0
            };
            let fx = drop_to(1, 0) - drop_to(-1, 0);
            let fz = drop_to(0, 1) - drop_to(0, -1);
            // Rotate the central half of the flow sprite with +V downhill.
            let len = (fx * fx + fz * fz).sqrt();
            if len > EPS {
                let (x, z) = ((x - 0.5) * 0.5 / len, (z - 0.5) * 0.5 / len);
                hit(
                    t,
                    (0, 1, 0),
                    flow,
                    0.5 + x * fz - z * fx,
                    0.5 + x * fx + z * fz,
                );
            } else {
                hit(t, (0, 1, 0), still, x, z);
            }
        }
    }

    // Same-fluid neighbours share both edge heights, even at different levels.
    // Only exposed edges need a side, clipped at the interpolated top.
    for (neighbor, t, normal, start, end) in [
        (north, -oz * inv_z, (0, 0, -1), nw, ne),
        (south, (1.0 - oz) * inv_z, (0, 0, 1), sw, se),
        (west, -ox * inv_x, (-1, 0, 0), nw, sw),
        (east, (1.0 - ox) * inv_x, (1, 0, 0), ne, se),
    ] {
        if neighbor != 0.0 || !range.contains(&t) {
            continue;
        }
        let along = if normal.0 == 0 {
            ox + dx * t
        } else {
            oz + dz * t
        };
        let y = oy + dy * t;
        if y <= start + along * (end - start) + EPS {
            let u = if normal.2 < 0 || normal.0 > 0 {
                1.0 - along
            } else {
                along
            };
            hit(t, normal, flow, u * 0.5, (1.0 - y) * 0.5);
        }
    }
    let t = -oy * inv_y;
    if range.contains(&t) {
        let below = at(0, -1, 0);
        if !below.solid && !same(below) {
            hit(t, (0, -1, 0), still, ox + dx * t, oz + dz * t);
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn intersect_fallback_cube(
    def: &BlockDef,
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    t_enter: f64,
    enter_nx: i32,
    enter_ny: i32,
    enter_nz: i32,
    cull_mask: u16,
) -> ModelHit {
    let (nx, ny, nz) = if enter_nx == 0 && enter_ny == 0 && enter_nz == 0 {
        dominant_axis_normal(-dx, -dy, -dz)
    } else {
        (enter_nx, enter_ny, enter_nz)
    };
    let fi = normal_to_face(nx, ny, nz);
    if (cull_mask & (1 << fi)) != 0 {
        return ModelHit::default();
    }
    let (lx, ly, lz) = (ox + dx * t_enter, oy + dy * t_enter, oz + dz * t_enter);
    let (u, v) = face_uv(lx, ly, lz, nx, ny, nz);
    ModelHit {
        hit: true,
        t: t_enter,
        nx: f64::from(nx),
        ny: f64::from(ny),
        nz: f64::from(nz),
        in_x: nx,
        in_y: ny,
        in_z: nz,
        u,
        v,
        sample: def.fallback_color,
        tint_index: None,
        shade: def.light_level < 12,
        translucent: def.transparent,
        emissive: def.light_level >= 12,
        tint_kind: TintKind::None,
        entity_light: false,
    }
}

/// Camera-facing rotation for non-fixed `billboard` displays, matching vanilla
/// `DisplayRenderer`: vertical yaws to the camera, horizontal pitches to it,
/// center does both. `None` means fixed (use the baked matrices).
/// Vanilla DisplayRenderer.calculateOrientation: billboards take the camera
/// angles (yaw - 180, -pitch), not the direction to the entity.
///
/// Vanilla culls a display whose camera distance exceeds
/// `view_range * entityDistanceScaling * 64` (default `view_range` 1.0).
/// The worker never sees the client's entity-distance slider, so it assumes
/// 1.0; the distance is measured to the entity position, like the client's
/// bounding-box test. Non-display entities carry `INFINITY` (no cull here).
fn in_view_range(de: &DisplayEntity, ox: f64, oy: f64, oz: f64, distance: f64) -> bool {
    if !de.view_range.is_finite() {
        return true;
    }
    let dx = de.anchor[0] - ox;
    let dy = de.anchor[1] - oy;
    let dz = de.anchor[2] - oz;
    dx * dx + dy * dy + dz * dz <= f64::from(de.view_range * 64.0).max(distance).powi(2)
}

fn billboard_matrices(de: &DisplayEntity, cam_rot: (f64, f64)) -> Option<(Affine3x4, Mat3)> {
    if de.billboard == 0 {
        return None;
    }
    let (cam_yaw, cam_pitch) = (cam_rot.0 - 180.0, -cam_rot.1);
    let (yaw, pitch) = match de.billboard {
        1 => (cam_yaw, de.pitch),
        2 => (de.yaw, cam_pitch),
        _ => (cam_yaw, cam_pitch),
    };
    let rot = Affine3x4::from_axis_angle(0.0, 1.0, 0.0, (-yaw).to_radians()).mul(
        &Affine3x4::from_axis_angle(1.0, 0.0, 0.0, pitch.to_radians()),
    );
    let fwd = Affine3x4::translation(de.anchor[0], de.anchor[1], de.anchor[2])
        .mul(&rot)
        .mul(&de.tail);
    let inv = fwd.invert()?;
    let fwd_rot = Affine3x4::normal_matrix_from_inverse(&inv);
    Some((inv, fwd_rot))
}

#[allow(clippy::too_many_arguments)]
fn intersect_display(
    de: &DisplayEntity,
    cam_rot: (f64, f64),
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    t_min: f64,
    t_max: f64,
) -> ModelHit {
    let (inv, fwd_rot) = match billboard_matrices(de, cam_rot) {
        Some((inv, fr)) => (inv, fr),
        None => (de.inv_mat, de.fwd_rot),
    };
    let (lox, loy, loz) = inv.apply_point(ox, oy, oz);
    let (ldx, ldy, ldz) = inv.apply_dir(dx, dy, dz);
    let inv_x = safe_inv(ldx);
    let inv_y = safe_inv(ldy);
    let inv_z = safe_inv(ldz);

    let mut h = match &de.model {
        Some(m) => intersect_baked_model(
            m, lox, loy, loz, ldx, ldy, ldz, inv_x, inv_y, inv_z, t_min, t_max, false, 0, 0, 0, 0,
        ),
        None => intersect_unit_box_fallback(
            de.fallback_color,
            lox,
            loy,
            loz,
            ldx,
            ldy,
            ldz,
            inv_x,
            inv_y,
            inv_z,
            t_min,
            t_max,
        ),
    };
    if !h.hit {
        return h;
    }
    if let Some((layer, [r, g, b])) = de.item_tint
        && h.tint_index == Some(layer)
    {
        let tint = |value, dye| (u16::from(value) * u16::from(dye) / 255) as u8;
        h.sample.r = tint(h.sample.r, r);
        h.sample.g = tint(h.sample.g, g);
        h.sample.b = tint(h.sample.b, b);
    }
    let (wnx, wny, wnz) = fwd_rot.apply_normal(h.nx, h.ny, h.nz);
    let (in_x, in_y, in_z) = dominant_axis_normal(wnx, wny, wnz);
    h.nx = wnx;
    h.ny = wny;
    h.nz = wnz;
    h.in_x = in_x;
    h.in_y = in_y;
    h.in_z = in_z;
    // shortcut: text quads are the only shade=false display faces we build;
    // a block/item model element with "shade": false would also go unlit.
    h.entity_light = h.shade;
    h
}

#[allow(clippy::too_many_arguments)]
fn intersect_unit_box_fallback(
    color: Texel,
    ox: f64,
    oy: f64,
    oz: f64,
    _dx: f64,
    _dy: f64,
    _dz: f64,
    inv_x: f64,
    inv_y: f64,
    inv_z: f64,
    t_min: f64,
    t_max: f64,
) -> ModelHit {
    let tx1 = (0.0 - ox) * inv_x;
    let tx2 = (1.0 - ox) * inv_x;
    let (tmin_x, tmax_x, nx) = if tx1 <= tx2 {
        (tx1, tx2, -1)
    } else {
        (tx2, tx1, 1)
    };
    let ty1 = (0.0 - oy) * inv_y;
    let ty2 = (1.0 - oy) * inv_y;
    let (tmin_y, tmax_y, ny) = if ty1 <= ty2 {
        (ty1, ty2, -1)
    } else {
        (ty2, ty1, 1)
    };
    let tz1 = (0.0 - oz) * inv_z;
    let tz2 = (1.0 - oz) * inv_z;
    let (tmin_z, tmax_z, nz) = if tz1 <= tz2 {
        (tz1, tz2, -1)
    } else {
        (tz2, tz1, 1)
    };

    let mut enter = t_min;
    let (mut hnx, mut hny, mut hnz) = (0, 0, 0);
    if tmin_x > enter {
        enter = tmin_x;
        (hnx, hny, hnz) = (nx, 0, 0);
    }
    if tmin_y > enter {
        enter = tmin_y;
        (hnx, hny, hnz) = (0, ny, 0);
    }
    if tmin_z > enter {
        enter = tmin_z;
        (hnx, hny, hnz) = (0, 0, nz);
    }
    let exit = t_max.min(tmax_x).min(tmax_y).min(tmax_z);
    if enter > exit || exit < t_min {
        return ModelHit::default();
    }
    if hnx == 0 && hny == 0 && hnz == 0 {
        if tmin_x >= tmin_y && tmin_x >= tmin_z {
            hnx = nx;
        } else if tmin_y >= tmin_z {
            hny = ny;
        } else {
            hnz = nz;
        }
    }
    ModelHit {
        hit: true,
        t: enter,
        nx: f64::from(hnx),
        ny: f64::from(hny),
        nz: f64::from(hnz),
        in_x: hnx,
        in_y: hny,
        in_z: hnz,
        u: 0.5,
        v: 0.5,
        sample: color,
        tint_index: None,
        shade: true,
        translucent: color.a < 250,
        emissive: false,
        tint_kind: TintKind::None,
        entity_light: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn intersect_baked_model(
    m: &BakedModel,
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    inv_x: f64,
    inv_y: f64,
    inv_z: f64,
    t_min: f64,
    t_max: f64,
    fast_cube: bool,
    enter_nx: i32,
    enter_ny: i32,
    enter_nz: i32,
    cull_mask: u16,
) -> ModelHit {
    if fast_cube && m.is_full_cube {
        let e = &m.elements[0];
        let (nx, ny, nz) = if enter_nx == 0 && enter_ny == 0 && enter_nz == 0 {
            dominant_axis_normal(-dx, -dy, -dz)
        } else {
            (enter_nx, enter_ny, enter_nz)
        };
        let fi = normal_to_face(nx, ny, nz);
        if (cull_mask & (1 << fi)) != 0 {
            return ModelHit::default();
        }
        let f = &e.faces[fi];
        if !f.present || face_culled(f, cull_mask) {
            return ModelHit::default();
        }
        let (lx, ly, lz) = (ox + dx * t_min, oy + dy * t_min, oz + dz * t_min);
        let px = face_sample(f, fi, lx, ly, lz, &e.box_aabb);
        if px.a <= 12 {
            // Transparent cutout on front face (e.g. leaves, glass) -> test back faces too.
            return intersect_baked_model(
                m,
                ox,
                oy,
                oz,
                dx,
                dy,
                dz,
                inv_x,
                inv_y,
                inv_z,
                t_min + 1e-4,
                t_max,
                false,
                0,
                0,
                0,
                cull_mask,
            );
        }
        let (u, v) = face_uv(lx, ly, lz, nx, ny, nz);
        return ModelHit {
            hit: true,
            t: t_min,
            nx: f64::from(nx),
            ny: f64::from(ny),
            nz: f64::from(nz),
            in_x: nx,
            in_y: ny,
            in_z: nz,
            u,
            v,
            sample: px,
            tint_index: f.tint_index,
            shade: f.shade,
            translucent: f.translucent,
            emissive: f.emissive,
            tint_kind: f.tint_kind,
            entity_light: false,
        };
    }

    // DDA accumulates cell crossings by addition. A model face on the same
    // boundary is computed by multiplication and can fall a few ulps before
    // the cell entry. Keep the tolerance below the cutout advance (1e-4).
    let t_min = if fast_cube {
        (t_min - 1e-8).max(0.0)
    } else {
        t_min
    };
    let mut best = ModelHit {
        t: t_max + 1.0,
        ..Default::default()
    };
    for e in &m.elements {
        if !e
            .bounds
            .hit_ray(ox, oy, oz, inv_x, inv_y, inv_z, t_min, best.t)
        {
            continue;
        }
        let (rox, roy, roz, rdx, rdy, rdz, rinv_x, rinv_y, rinv_z) = if e.has_rot {
            let (px, py, pz) = e.inv_mat.apply_point(ox, oy, oz);
            let (ddx, ddy, ddz) = e.inv_mat.apply_dir(dx, dy, dz);
            (
                px,
                py,
                pz,
                ddx,
                ddy,
                ddz,
                safe_inv(ddx),
                safe_inv(ddy),
                safe_inv(ddz),
            )
        } else {
            (ox, oy, oz, dx, dy, dz, inv_x, inv_y, inv_z)
        };
        let h = intersect_element_faces(
            e,
            rox,
            roy,
            roz,
            rdx,
            rdy,
            rdz,
            rinv_x,
            rinv_y,
            rinv_z,
            t_min,
            best.t.min(t_max),
            cull_mask,
        );
        if h.hit && h.t < best.t {
            best = h;
        }
    }
    for t in &m.tris {
        if let Some(h) = intersect_tri(t, ox, oy, oz, dx, dy, dz, t_min, best.t.min(t_max)) {
            best = h;
        }
    }
    best
}

/// Double-sided Möller–Trumbore hit on one baked OBJ triangle (block space).
#[allow(clippy::too_many_arguments)]
fn intersect_tri(
    t: &BakedTri,
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    t_min: f64,
    t_max: f64,
) -> Option<ModelHit> {
    let (e1x, e1y, e1z) = (t.v1[0] - t.v0[0], t.v1[1] - t.v0[1], t.v1[2] - t.v0[2]);
    let (e2x, e2y, e2z) = (t.v2[0] - t.v0[0], t.v2[1] - t.v0[1], t.v2[2] - t.v0[2]);
    let (px, py, pz) = (
        dy * e2z - dz * e2y,
        dz * e2x - dx * e2z,
        dx * e2y - dy * e2x,
    );
    let det = e1x * px + e1y * py + e1z * pz;
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let (tx, ty, tz) = (ox - t.v0[0], oy - t.v0[1], oz - t.v0[2]);
    let u = (tx * px + ty * py + tz * pz) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let (qx, qy, qz) = (
        ty * e1z - tz * e1y,
        tz * e1x - tx * e1z,
        tx * e1y - ty * e1x,
    );
    let v = (dx * qx + dy * qy + dz * qz) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let th = (e2x * qx + e2y * qy + e2z * qz) * inv;
    if th < t_min || th > t_max {
        return None;
    }
    let w0 = 1.0 - u - v;
    let (su, sv) = (
        (t.uv0[0] as f64 * w0 + t.uv1[0] as f64 * u + t.uv2[0] as f64 * v) as f32,
        (t.uv0[1] as f64 * w0 + t.uv1[1] as f64 * u + t.uv2[1] as f64 * v) as f32,
    );
    let sample = t
        .tex
        .as_ref()
        .map(|tex| tex.sample(su, sv))
        .unwrap_or_default();
    if sample.a <= 12 {
        return None;
    }
    let (in_x, in_y, in_z) = dominant_axis_normal(t.n[0], t.n[1], t.n[2]);
    Some(ModelHit {
        hit: true,
        t: th,
        nx: t.n[0],
        ny: t.n[1],
        nz: t.n[2],
        in_x,
        in_y,
        in_z,
        u: su,
        v: sv,
        sample,
        shade: t.shade,
        translucent: t.translucent,
        emissive: t.emissive,
        entity_light: false,
        tint_index: None,
        tint_kind: TintKind::None,
    })
}

#[allow(clippy::too_many_arguments)]
fn intersect_element_faces(
    e: &BakedElement,
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    inv_x: f64,
    inv_y: f64,
    inv_z: f64,
    t_min: f64,
    t_max: f64,
    cull_mask: u16,
) -> ModelHit {
    let b = &e.box_aabb;
    let tx1 = (b.min_x - ox) * inv_x;
    let tx2 = (b.max_x - ox) * inv_x;
    let (tmin_x, tmax_x, fnx_min, fnx_max) = if tx1 <= tx2 {
        (tx1, tx2, -1, 1)
    } else {
        (tx2, tx1, 1, -1)
    };

    let ty1 = (b.min_y - oy) * inv_y;
    let ty2 = (b.max_y - oy) * inv_y;
    let (tmin_y, tmax_y, fny_min, fny_max) = if ty1 <= ty2 {
        (ty1, ty2, -1, 1)
    } else {
        (ty2, ty1, 1, -1)
    };

    let tz1 = (b.min_z - oz) * inv_z;
    let tz2 = (b.max_z - oz) * inv_z;
    let (tmin_z, tmax_z, fnz_min, fnz_max) = if tz1 <= tz2 {
        (tz1, tz2, -1, 1)
    } else {
        (tz2, tz1, 1, -1)
    };

    let mut enter = tmin_x;
    let (mut enx, mut eny, mut enz) = (fnx_min, 0, 0);
    if tmin_y > enter {
        enter = tmin_y;
        (enx, eny, enz) = (0, fny_min, 0);
    }
    if tmin_z > enter {
        enter = tmin_z;
        (enx, eny, enz) = (0, 0, fnz_min);
    }

    let mut exit = tmax_x;
    let (mut xnx, mut xny, mut xnz) = (fnx_max, 0, 0);
    if tmax_y < exit {
        exit = tmax_y;
        (xnx, xny, xnz) = (0, fny_max, 0);
    }
    if tmax_z < exit {
        exit = tmax_z;
        (xnx, xny, xnz) = (0, 0, fnz_max);
    }

    if enter > exit || exit < t_min || enter > t_max {
        return ModelHit::default();
    }

    let test_face = |t: f64, lnx: i32, lny: i32, lnz: i32, flip: bool| -> Option<ModelHit> {
        if t < t_min || t > t_max {
            return None;
        }
        let fi = normal_to_face(lnx, lny, lnz);
        if !e.has_rot && (cull_mask & (1 << fi)) != 0 {
            return None;
        }
        let f = &e.faces[fi];
        if !f.present || face_culled(f, cull_mask) {
            return None;
        }
        let (lx, ly, lz) = (ox + dx * t, oy + dy * t, oz + dz * t);
        let px = face_sample(f, fi, lx, ly, lz, b);
        if px.a == 0 || (!f.translucent && px.a <= 12) {
            return None;
        }
        let (mut nx, mut ny, mut nz) = (f64::from(lnx), f64::from(lny), f64::from(lnz));
        if flip {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }
        let (wnx, wny, wnz) = if e.has_rot {
            e.fwd_rot.apply_normal(nx, ny, nz)
        } else {
            (nx, ny, nz)
        };
        let (in_x, in_y, in_z) = dominant_axis_normal(wnx, wny, wnz);
        let (u, v) = face_uv(lx, ly, lz, lnx, lny, lnz);
        Some(ModelHit {
            hit: true,
            t,
            nx: wnx,
            ny: wny,
            nz: wnz,
            in_x,
            in_y,
            in_z,
            u,
            v,
            sample: px,
            tint_index: f.tint_index,
            shade: f.shade,
            translucent: f.translucent,
            emissive: f.emissive,
            tint_kind: f.tint_kind,
            entity_light: false,
        })
    };

    if let Some(hit) = test_face(enter, enx, eny, enz, false) {
        return hit;
    }
    if e.single_sided {
        return ModelHit::default();
    }
    if let Some(hit) = test_face(exit, xnx, xny, xnz, true) {
        return hit;
    }
    ModelHit::default()
}

/// `minecraft_mix_light`: ambient 0.4 plus 0.6 per level light
/// (0.2, 1, -0.7) and (-0.2, 1, 0.7), normalized, capped at 1.
fn entity_diffuse(nx: f64, ny: f64, nz: f64) -> f32 {
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
    let (nx, ny, nz) = (nx / len, ny / len, nz / len);
    let k = 1.0 / (0.2f64 * 0.2 + 1.0 + 0.7 * 0.7).sqrt();
    let l0 = ((0.2 * nx + ny - 0.7 * nz) * k).max(0.0);
    let l1 = ((-0.2 * nx + ny + 0.7 * nz) * k).max(0.0);
    ((l0 + l1) * 0.6 + 0.4).min(1.0) as f32
}

/// Shades a surface hit using Mojang's exact vanilla sRGB framebuffer pipeline:
/// `albedo_srgb * lightmap_srgb * face_shade * ao`; fog is applied by the caller.
#[allow(clippy::too_many_arguments)]
fn shade_hit(
    w: &WorldScene,
    lut: &[[Rgb; 16]; 16],
    vx: i32,
    vy: i32,
    vz: i32,
    h: &ModelHit,
    use_ao: bool,
    brightness_override: Option<(u8, u8)>,
    entity_pos: Option<[f64; 3]>,
    hx: f64,
    hy: f64,
    hz: f64,
) -> Rgb {
    let mut ar = f32::from(h.sample.r) / 255.0;
    let mut ag = f32::from(h.sample.g) / 255.0;
    let mut ab = f32::from(h.sample.b) / 255.0;
    // Biome/state tints are baked as plains white in tests and resolved here per block.
    if h.tint_kind.is_dynamic() {
        let def = &w.defs[w.block_id_at(vx, vy, vz) as usize];
        if let Some(tint) = w.resolve_tint(h.tint_kind, def.tint_param, vx, vy, vz) {
            ar *= tint[0];
            ag *= tint[1];
            ab *= tint[2];
        }
    }

    if h.emissive {
        return Rgb::new(ar, ag, ab);
    }

    // Displays go through the entity shaders (minecraft_mix_light with the
    // level lights of Lighting.setupLevel); world blocks use ClientLevel.getShade.
    let face_shade: f32 = if h.entity_light {
        entity_diffuse(h.nx, h.ny, h.nz)
    } else if h.shade {
        if h.in_y > 0 {
            1.00
        } else if h.in_y < 0 {
            0.50
        } else if h.in_z != 0 {
            0.80
        } else {
            0.60
        }
    } else {
        1.00
    };

    let lit = if let Some((sk, bl)) = brightness_override {
        lut[sk.min(15) as usize][bl.min(15) as usize]
    } else if let Some(pos) = entity_pos {
        // Vanilla lights a whole display entity by the single light value at
        // its position (no per-hit sampling, no AO, no neighbour search).
        let (sk, bl, _) = w.light_at(
            pos[0].floor() as i32,
            pos[1].floor() as i32,
            pos[2].floor() as i32,
        );
        lut[sk.min(15) as usize][bl.min(15) as usize]
    } else if use_ao {
        smooth_minecraft_light(w, lut, vx, vy, vz, h.in_x, h.in_y, h.in_z, h.u, h.v)
    } else {
        let sx = (hx + h.nx * 0.15).floor() as i32;
        let sy = (hy + h.ny * 0.15).floor() as i32;
        let sz = (hz + h.nz * 0.15).floor() as i32;
        let (mut sk, mut bl) = if !w.is_opaque(sx, sy, sz) {
            let (s, b, _) = w.light_at(sx, sy, sz);
            (s, b)
        } else {
            (0, 0)
        };
        if sk == 0 && bl == 0 && !w.is_opaque(vx, vy, vz) {
            let (s, b, _) = w.light_at(vx, vy, vz);
            sk = s;
            bl = b;
        }
        if sk == 0 && bl == 0 {
            for (dx, dy, dz) in [
                (0, 1, 0),
                (1, 0, 0),
                (-1, 0, 0),
                (0, 0, 1),
                (0, 0, -1),
                (0, -1, 0),
            ] {
                let (nx, ny, nz) = (sx + dx, sy + dy, sz + dz);
                if !w.is_opaque(nx, ny, nz) {
                    let (s, b, _) = w.light_at(nx, ny, nz);
                    sk = sk.max(s);
                    bl = bl.max(b);
                }
            }
        }
        lut[sk as usize][bl as usize]
    };

    Rgb::new(
        ar * lit.r * face_shade,
        ag * lit.g * face_shade,
        ab * lit.b * face_shade,
    )
}

#[allow(clippy::too_many_arguments)]
fn smooth_minecraft_light_corners(
    w: &WorldScene,
    lut: &[[Rgb; 16]; 16],
    vx: i32,
    vy: i32,
    vz: i32,
    nx: i32,
    ny: i32,
    nz: i32,
) -> [Rgb; 4] {
    let (px, py, pz) = (vx + nx, vy + ny, vz + nz);
    let (t1x, t1y, t1z, t2x, t2y, t2z) = if ny != 0 {
        (1, 0, 0, 0, 0, -1)
    } else if nx != 0 {
        (0, 0, 1, 0, 1, 0)
    } else {
        (1, 0, 0, 0, 1, 0)
    };

    let (base_sky, base_blk, _) = w.light_at(px, py, pz);
    const AO_CURVE: [f32; 4] = [1.00, 0.80, 0.60, 0.40];

    let sample_edge = |dx: i32, dy: i32, dz: i32| -> (bool, u8, u8, bool) {
        let (x, y, z) = (px + dx, py + dy, pz + dz);
        let opaque = w.is_opaque(x, y, z);
        if opaque {
            (true, 0, 0, false)
        } else {
            let (sk, bl, ok) = w.light_at(x, y, z);
            (false, sk, bl, ok)
        }
    };

    let u_neg = sample_edge(-t1x, -t1y, -t1z);
    let u_pos = sample_edge(t1x, t1y, t1z);
    let v_neg = sample_edge(-t2x, -t2y, -t2z);
    let v_pos = sample_edge(t2x, t2y, t2z);

    let corner = |su: i32, sv: i32, e1: (bool, u8, u8, bool), e2: (bool, u8, u8, bool)| -> Rgb {
        let mut sky_sum = f32::from(base_sky);
        let mut blk_sum = f32::from(base_blk);
        let mut cnt = 1.0f32;

        if !e1.0 && e1.3 {
            sky_sum += f32::from(e1.1);
            blk_sum += f32::from(e1.2);
            cnt += 1.0;
        }
        if !e2.0 && e2.3 {
            sky_sum += f32::from(e2.1);
            blk_sum += f32::from(e2.2);
            cnt += 1.0;
        }
        let occ = if e1.0 && e2.0 {
            3
        } else {
            let (xc, yc, zc) = (
                px + su * t1x + sv * t2x,
                py + su * t1y + sv * t2y,
                pz + su * t1z + sv * t2z,
            );
            let oc = w.is_opaque(xc, yc, zc);
            if !oc {
                let (sk, bl, ok) = w.light_at(xc, yc, zc);
                if ok {
                    sky_sum += f32::from(sk);
                    blk_sum += f32::from(bl);
                    cnt += 1.0;
                }
            }
            usize::from(e1.0) + usize::from(e2.0) + usize::from(oc)
        };

        let s_avg = (sky_sum / cnt).round().clamp(0.0, 15.0) as usize;
        let b_avg = (blk_sum / cnt).round().clamp(0.0, 15.0) as usize;
        let ao = AO_CURVE[occ];
        let l = lut[s_avg][b_avg];
        Rgb::new(l.r * ao, l.g * ao, l.b * ao)
    };

    [
        corner(-1, -1, u_neg, v_neg),
        corner(1, -1, u_pos, v_neg),
        corner(-1, 1, u_neg, v_pos),
        corner(1, 1, u_pos, v_pos),
    ]
}

/// Mojang `ModelBlockRenderer.AmbientOcclusionFace` 4-corner smooth lighting & vertex AO.
/// Each corner averages the light and shade-brightness (`0.2` opaque / `1.0` non-opaque)
/// of the 4 adjacent cells around the vertex -> AO `[1.0, 0.8, 0.6, 0.4]`.
#[allow(clippy::too_many_arguments)]
fn smooth_minecraft_light(
    w: &WorldScene,
    lut: &[[Rgb; 16]; 16],
    vx: i32,
    vy: i32,
    vz: i32,
    nx: i32,
    ny: i32,
    nz: i32,
    u: f32,
    v: f32,
) -> Rgb {
    let [c00, c10, c01, c11] = smooth_minecraft_light_corners(w, lut, vx, vy, vz, nx, ny, nz);
    let bot = c00.lerp(c10, u);
    let top = c01.lerp(c11, u);
    bot.lerp(top, v)
}

/// Vanilla Overworld sky dome (plains `#78a7ff` zenith, `#c0d8ff` horizon at noon),
/// sun, moon and stars from the requested time, + 3D Fancy blocky Minecraft clouds
/// at `y = 192..196`.
fn eval_sky(ctx: &SkyCtx, ox: f64, oy: f64, oz: f64, dx: f64, dy: f64, dz: f64) -> Rgb {
    if ctx.studio {
        let t = ((dy as f32) * 0.5 + 0.5).clamp(0.0, 1.0);
        let bottom = Rgb::new(0.79, 0.82, 0.86);
        let top = Rgb::new(0.93, 0.95, 0.97);
        return bottom.lerp(top, t);
    }
    let mut c = ctx.sky.base(dx, dy, dz, ctx.view, oy);

    // Classic 3D Fancy Minecraft clouds: 4-block thick slabs at y = 192..196.
    const CLOUD_BOT: f64 = 192.0;
    const CLOUD_TOP: f64 = 196.0;
    if dy > 0.03 && oy < CLOUD_TOP {
        let t0 = ((CLOUD_BOT - oy) / dy).max(0.0);
        let t1 = (CLOUD_TOP - oy) / dy;
        if t1 > t0
            && t0 < 900.0
            && let Some(col) =
                trace_cloud_slab(ctx.clouds, ctx.sky.cloud_tint, ox, oz, dx, dz, t0, t1)
        {
            let fade = (((dy - 0.03) * 4.5).clamp(0.0, 1.0) as f32) * 0.82;
            c = c.lerp(col, fade);
        }
    }
    c
}

#[inline]
fn is_cloud_cell(clouds: Option<&CloudPattern>, cx: i32, cz: i32) -> bool {
    if let Some(pat) = clouds {
        return pat.is_solid(cx, cz);
    }
    let mx = cx.div_euclid(3);
    let mz = cz.div_euclid(2);
    let macro_h = hash2d(99173, mx, mz) % 10;
    let detail_h = hash2d(31337, cx, cz) % 10;
    macro_h < 3 && detail_h < 7
}

#[inline]
fn hash2d(seed: u32, x: i32, z: i32) -> u32 {
    let mut h = seed ^ (x as u32).wrapping_mul(374_761_393) ^ (z as u32).wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

#[allow(clippy::too_many_arguments)]
fn trace_cloud_slab(
    clouds: Option<&CloudPattern>,
    tint: Rgb,
    ox: f64,
    oz: f64,
    dx: f64,
    dz: f64,
    t0: f64,
    t1: f64,
) -> Option<Rgb> {
    // Vanilla Minecraft cloud cell size is 12x12 blocks.
    const CELL: f64 = 12.0;
    let px = (ox + dx * t0) / CELL;
    let pz = (oz + dz * t0) / CELL;
    let mut cx = px.floor() as i32;
    let mut cz = pz.floor() as i32;
    if is_cloud_cell(clouds, cx, cz) {
        // Underside of Minecraft cloud slab: ~0.70 brightness with cool sky tint.
        return Some(tinted(Rgb::new(0.75, 0.79, 0.87), tint));
    }
    let step_x = if dx >= 0.0 { 1 } else { -1 };
    let step_z = if dz >= 0.0 { 1 } else { -1 };
    let inv_x = safe_inv(dx / CELL);
    let inv_z = safe_inv(dz / CELL);
    let t_delta_x = inv_x.abs();
    let t_delta_z = inv_z.abs();
    let mut t_max_x = t0 + next_boundary(px, dx / CELL, inv_x, cx, step_x);
    let mut t_max_z = t0 + next_boundary(pz, dz / CELL, inv_z, cz, step_z);

    for _ in 0..8 {
        let is_x = t_max_x < t_max_z;
        let t_next = if is_x {
            let t = t_max_x;
            cx += step_x;
            t_max_x += t_delta_x;
            t
        } else {
            let t = t_max_z;
            cz += step_z;
            t_max_z += t_delta_z;
            t
        };
        if t_next > t1 {
            return None;
        }
        if is_cloud_cell(clouds, cx, cz) {
            // Minecraft Fancy cloud sides: E/W = 0.9, N/S = 0.8.
            return Some(tinted(
                if is_x {
                    Rgb::new(0.90, 0.92, 0.96)
                } else {
                    Rgb::new(0.83, 0.86, 0.92)
                },
                tint,
            ));
        }
    }
    None
}

#[inline]
fn tinted(c: Rgb, tint: Rgb) -> Rgb {
    Rgb::new(c.r * tint.r, c.g * tint.g, c.b * tint.b)
}

#[inline]
fn face_uv(lx: f64, ly: f64, lz: f64, nx: i32, ny: i32, _nz: i32) -> (f32, f32) {
    let c = |v: f64| v.clamp(0.0, 1.0) as f32;
    if ny != 0 {
        (c(lx), c(1.0 - lz))
    } else if nx != 0 {
        (c(lz), c(ly))
    } else {
        (c(lx), c(ly))
    }
}

#[inline]
fn next_boundary(o: f64, d: f64, inv: f64, v: i32, step: i32) -> f64 {
    if d.abs() < 1e-9 {
        return 1e9;
    }
    let b = if step > 0 {
        f64::from(v + 1)
    } else {
        f64::from(v)
    };
    (b - o) * inv
}

fn clip_world_bounds(
    w: &WorldScene,
    ox: f64,
    oy: f64,
    oz: f64,
    inv_x: f64,
    inv_y: f64,
    inv_z: f64,
) -> Option<(f64, f64)> {
    let (min_x, max_x) = (f64::from(w.min_x), f64::from(w.max_x + 1));
    let (min_y, max_y) = (f64::from(w.min_y), f64::from(w.max_y + 1));
    let (min_z, max_z) = (f64::from(w.min_z), f64::from(w.max_z + 1));

    let tx1 = (min_x - ox) * inv_x;
    let tx2 = (max_x - ox) * inv_x;
    let (tmin_x, tmax_x) = if tx1 <= tx2 { (tx1, tx2) } else { (tx2, tx1) };

    let ty1 = (min_y - oy) * inv_y;
    let ty2 = (max_y - oy) * inv_y;
    let (tmin_y, tmax_y) = if ty1 <= ty2 { (ty1, ty2) } else { (ty2, ty1) };

    let tz1 = (min_z - oz) * inv_z;
    let tz2 = (max_z - oz) * inv_z;
    let (tmin_z, tmax_z) = if tz1 <= tz2 { (tz1, tz2) } else { (tz2, tz1) };

    let enter = 0.0f64.max(tmin_x).max(tmin_y).max(tmin_z);
    let exit = tmax_x.min(tmax_y).min(tmax_z);
    if exit >= enter && exit >= 0.0 {
        Some((enter, exit))
    } else {
        None
    }
}

fn world_entry_normal(w: &WorldScene, px: f64, py: f64, pz: f64) -> (i32, i32, i32) {
    let mut best = (px - f64::from(w.min_x)).abs();
    let (mut nx, mut ny, mut nz) = (-1, 0, 0);
    let checks = [
        ((px - f64::from(w.max_x + 1)).abs(), (1, 0, 0)),
        ((py - f64::from(w.min_y)).abs(), (0, -1, 0)),
        ((py - f64::from(w.max_y + 1)).abs(), (0, 1, 0)),
        ((pz - f64::from(w.min_z)).abs(), (0, 0, -1)),
        ((pz - f64::from(w.max_z + 1)).abs(), (0, 0, 1)),
    ];
    for (d, n) in checks {
        if d < best {
            best = d;
            (nx, ny, nz) = n;
        }
    }
    (nx, ny, nz)
}

#[inline]
fn dominant_axis_normal(dx: f64, dy: f64, dz: f64) -> (i32, i32, i32) {
    let (ax, ay, az) = (dx.abs(), dy.abs(), dz.abs());
    if ax >= ay && ax >= az {
        (if dx >= 0.0 { 1 } else { -1 }, 0, 0)
    } else if ay >= az {
        (0, if dy >= 0.0 { 1 } else { -1 }, 0)
    } else {
        (0, 0, if dz >= 0.0 { 1 } else { -1 })
    }
}

#[cfg(test)]
mod tests {
    use super::{entity_diffuse, intersect_baked_model};
    use crate::assets::{BakedModel, BakedTri, TexImage, Texel};
    use std::sync::Arc;

    #[test]
    fn obj_triangle_beyond_the_interval_is_not_hit() {
        let opaque = Texel {
            r: 200,
            g: 10,
            b: 10,
            a: 255,
        };
        let tri = BakedTri {
            v0: [-1.0, -1.0, 2.0],
            v1: [3.0, -1.0, 2.0],
            v2: [-1.0, 3.0, 2.0],
            uv0: [0.0, 0.0],
            uv1: [1.0, 0.0],
            uv2: [0.0, 1.0],
            n: [0.0, 0.0, -1.0],
            tex: Some(Arc::new(TexImage {
                mips: Default::default(),
                w: 1,
                h: 1,
                pix: vec![opaque],
                has_transparent: false,
                has_translucent: false,
            })),
            tint: [1.0; 3],
            shade: true,
            translucent: false,
            emissive: false,
        };
        let m = BakedModel {
            elements: Vec::new(),
            tris: vec![tri],
            invisible: false,
            full_opaque: false,
            occludes: false,
            is_full_cube: false,
            transparent: false,
            is_water: false,
            cull_same_neighbor: false,
            cullface_dirs: 0,
            fusion_unresolved: false,
            light_level: 0,
        };
        let hit = |t_max| {
            intersect_baked_model(
                &m, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0, 1e30, 1e30, 1.0, 0.0, t_max, false, 0, 0, 0, 0,
            )
        };
        // The triangle sits at t=2: inside a 3-long interval, outside a 1.5-long one.
        assert!(hit(3.0).hit);
        assert!(!hit(1.5).hit);
    }

    #[test]
    fn display_faces_use_entity_lighting() {
        // minecraft_mix_light with the level lights: top full, bottom ambient,
        // north/south 0.74, east/west 0.50 (block shading would give 0.8/0.6).
        assert!((entity_diffuse(0.0, 1.0, 0.0) - 1.0).abs() < 1e-6);
        assert!((entity_diffuse(0.0, -1.0, 0.0) - 0.4).abs() < 1e-6);
        assert!((entity_diffuse(0.0, 0.0, -1.0) - 0.7395).abs() < 1e-3);
        assert!((entity_diffuse(0.0, 0.0, 1.0) - 0.7395).abs() < 1e-3);
        assert!((entity_diffuse(1.0, 0.0, 0.0) - 0.4970).abs() < 1e-3);
    }
}
