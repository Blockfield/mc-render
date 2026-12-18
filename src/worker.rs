//! Persistent JSON-lines stdio worker protocol compatible with Blockfield's `cp/render.Manager`.
//!
//! Input (one JSON object per line on stdin):
//!   `{"id":"shot-1","packagePath":"/data/map.zip","mapId":"cache","camera":{...}}`
//! Output (one JSON object per line on stdout):
//!   `{"id":"shot-1","ok":true,"pngBase64":"..."}`
//!   `{"id":"shot-1","ok":false,"error":"..."}`

use std::io::{BufRead, Write};
use std::path::Path;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};

use crate::assets::AssetPack;
use crate::renderer::{
    Camera, CameraBasisEcho, encode_png, raster, render_rgb_with_overlay_warnings,
};
use crate::sky::Environment;
use crate::world::{EntityWarnings, Need, SceneCache};

/// A render request. The camera object also carries the optional `timeOfDay`
/// (day ticks) and `weather` (`clear`, `rain`, `thunder`) fields, parsed into `env`.
#[derive(Debug, Deserialize)]
#[serde(from = "RawRequest")]
pub struct WorkerRequest {
    pub id: String,
    pub package_path: String,
    pub map_id: String,
    pub camera: Camera,
    pub env: Environment,
    pub avoid_solid: bool,
    pub raster: bool,
    pub panorama: bool,
    pub webp: bool,
    pub display_cull_distance: f64,
    pub preview: Option<PreviewSpec>,
    /// Milliseconds from receipt to the response; past it the frame draws
    /// what is ready and reports `partial`.
    pub deadline_ms: Option<u64>,
}

/// A smaller WebP for inline display, made from the same pixels as the frame.
/// Sent when `always` or when the frame is larger than `maxBytes`; the width
/// shrinks by a third until the preview fits `maxBytes` (never below 128 px).
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewSpec {
    pub width: u32,
    #[serde(default = "default_preview_quality")]
    pub quality: u8,
    pub max_bytes: usize,
    #[serde(default)]
    pub always: bool,
}

fn default_preview_quality() -> u8 {
    84
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewOut {
    pub webp_base64: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawRequest {
    id: String,
    package_path: String,
    #[serde(default)]
    map_id: String,
    camera: RawCamera,
    #[serde(default)]
    deadline_ms: Option<u64>,
}

#[derive(Deserialize)]
struct RawCamera {
    #[serde(default, rename = "avoidSolid")]
    avoid_solid: bool,
    #[serde(default)]
    raster: Option<bool>,
    #[serde(default)]
    panorama: bool,
    #[serde(default)]
    format: Format,
    #[serde(default, rename = "displayCullDistance")]
    display_cull_distance: f64,
    #[serde(default)]
    preview: Option<PreviewSpec>,
    #[serde(flatten)]
    camera: Camera,
    #[serde(flatten)]
    env: Environment,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Format {
    #[default]
    Png,
    Webp,
}

impl From<RawRequest> for WorkerRequest {
    fn from(raw: RawRequest) -> Self {
        Self {
            id: raw.id,
            package_path: raw.package_path,
            map_id: raw.map_id,
            camera: raw.camera.camera,
            env: raw.camera.env,
            avoid_solid: raw.camera.avoid_solid,
            raster: raw.camera.raster.unwrap_or(raw.camera.panorama),
            panorama: raw.camera.panorama,
            webp: matches!(raw.camera.format, Format::Webp),
            display_cull_distance: raw.camera.display_cull_distance.clamp(0., 256.),
            preview: raw.camera.preview,
            deadline_ms: raw.deadline_ms.filter(|&ms| ms > 0),
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projection: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_block: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adjusted_from: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub renderer: Option<&'static str>,
    #[serde(skip_serializing_if = "EntityWarnings::is_empty")]
    pub entity_warnings: EntityWarnings,
    pub id: String,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub png_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub webp_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<PreviewOut>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera: Option<Camera>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_basis: Option<CameraBasisEcho>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Where the shot spent its time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<Timings>,
}

/// Stage times of one shot, in milliseconds.
#[derive(Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Timings {
    /// Scene lookup or load; `scene` says which.
    pub load_ms: u64,
    /// `hit` (cached), `incremental` (changed chunks re-read) or `full`.
    pub scene: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_chunks: Option<usize>,
    /// Why a full load replaced an incremental one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incremental_fallback: Option<String>,
    pub render_ms: u64,
    pub encode_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raster: Option<raster::Stats>,
    /// The deadline cut the frame short: far chunks not read
    /// (`deferredChunks`) or far sections not meshed. A later shot from the
    /// same place completes it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub partial: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub deferred_chunks: bool,
}

/// Distance a deadline-bound shot reads first; the rest of its view follows
/// when time allows.
const NEAR_VIEW_BLOCKS: f64 = 96.;
/// Share of the deadline kept for encoding and the response.
const ENCODE_RESERVE: f64 = 0.12;

/// Hands freed heap pages back to the OS so an idle worker does not hold its
/// peak RSS after a mesh or scene load.
fn release_free_heap() {
    let _ = mimalloc::MiMalloc;
    unsafe extern "C" {
        fn mi_collect(force: bool);
    }
    // SAFETY: mi_collect triggers mimalloc's own heap collection and OS page purge.
    unsafe { mi_collect(true) };
}

/// `{"id":…,"trim":true}` frees the cached terrain mesh while the worker
/// idles; loaded scenes stay, and the next shot rebuilds the mesh.
#[derive(Deserialize)]
struct Trim {
    id: String,
    trim: bool,
}

impl WorkerResponse {
    /// A response without a frame: ok when `error` is None.
    fn bare(id: String, error: Option<String>) -> Self {
        Self {
            projection: None,
            camera_block: None,
            adjusted_from: None,
            renderer: None,
            entity_warnings: EntityWarnings::default(),
            id,
            ok: error.is_none(),
            png_base64: None,
            webp_base64: None,
            preview: None,
            error,
            camera: None,
            camera_basis: None,
            warnings: Vec::new(),
            timings: None,
        }
    }
}

pub fn handle_request(
    req: &WorkerRequest,
    cache: &SceneCache,
    assets: Option<&AssetPack>,
) -> WorkerResponse {
    render_request(req, cache, assets, &mut raster::Cache::default())
}

fn render_request(
    req: &WorkerRequest,
    cache: &SceneCache,
    assets: Option<&AssetPack>,
    raster: &mut raster::Cache,
) -> WorkerResponse {
    if req.package_path.trim().is_empty() {
        return WorkerResponse::bare(req.id.clone(), Some("packagePath is required".to_owned()));
    }
    let path = Path::new(&req.package_path);
    // Echo the normalized camera and basis so callers reconstruct pixel rays
    // from exactly what was rendered (clamped width/height/FOV/pitch).
    let mut cam = if req.panorama {
        req.camera.panorama()
    } else {
        req.camera.normalized()
    };
    let mut adjusted_from = None;
    let mut camera_block = None;
    let mut renderer = "ray";
    let started = std::time::Instant::now();
    let mut timings = Timings::default();
    dbg_mem("before load");
    let need = Need {
        eyes: vec![[cam.x, cam.z]],
        view: cam.view_blocks(),
    };
    // `MC_RENDER_LAZY=0` loads whole packages, as before lazy loading.
    let lazy = std::env::var("MC_RENDER_LAZY").map_or(true, |v| v != "0");
    let budget = req.deadline_ms.map(std::time::Duration::from_millis);
    let load_deadline = budget.map(|b| started + b.mul_f64(0.82));
    let loaded = match budget {
        // Near chunks first; the far ring only when it fits: reading it
        // costs about three times the near disc.
        Some(budget) if lazy && need.view > NEAR_VIEW_BLOCKS => {
            let near = Need {
                eyes: need.eyes.clone(),
                view: NEAR_VIEW_BLOCKS,
            };
            cache
                .get_for_map_before(path, &req.map_id, assets, Some(&near), load_deadline)
                .and_then(|(scene, how)| {
                    // The full view covers about four times the near disc's
                    // area; read the far ring only when the time left after
                    // reading and encoding can hold it.
                    let spent = started.elapsed();
                    if spent * 4 > budget.mul_f64(0.85) {
                        timings.deferred_chunks = scene.has_missing(&need);
                        return Ok((scene, how));
                    }
                    // Release the near-only scene before asking for more:
                    // the cache extends a scene in place only while nobody
                    // else holds it.
                    timings.deferred_chunks = scene.has_missing(&need);
                    drop(scene);
                    let (scene, full_how) = cache.get_for_map_before(
                        path,
                        &req.map_id,
                        assets,
                        Some(&need),
                        load_deadline,
                    )?;
                    timings.deferred_chunks = scene.has_missing(&need);
                    Ok((scene, full_how))
                })
        }
        _ => cache.get_for_map_before(
            path,
            &req.map_id,
            assets,
            lazy.then_some(&need),
            load_deadline,
        ),
    };
    raster.deadline = budget.map(|b| started + b.mul_f64(1. - ENCODE_RESERVE));
    dbg_mem("after load");
    timings.load_ms = started.elapsed().as_millis() as u64;
    match loaded.and_then(|(scene, how)| {
        timings.scene = how.kind;
        timings.changed_chunks = how.changed;
        timings.incremental_fallback = how.fallback;
        let rendering = std::time::Instant::now();
        let cell = |y: f64| {
            scene.camera_cell_at(cam.x.floor() as i32, y.floor() as i32, cam.z.floor() as i32)
        };
        if req.avoid_solid
            && cell(cam.y) != 0
            && let Some(y) = (1..=384).map(|i| cam.y + i as f64).find(|&y| cell(y) == 0)
        {
            adjusted_from = Some([cam.x, cam.y, cam.z]);
            cam.y = y;
        }
        camera_block = Some(scene.defs[cell(cam.y) as usize].id.clone());
        let (rgb, overlay_layers_dropped) = if req.raster
            && let Some(rgb) = raster.render_rgb(
                &scene,
                assets,
                cam,
                req.env,
                req.display_cull_distance,
                req.panorama,
            ) {
            renderer = "raster";
            timings.raster = Some(raster.stats);
            timings.partial |= raster.stats.sections_deferred > 0;
            (rgb, 0)
        } else {
            // Ray tracing takes seconds per Full HD frame: 4K would take minutes.
            if cam.width * cam.height > 1920 * 1080 {
                return Err(
                    "frames above 1920x1080 need the raster renderer; this scene uses ray".into(),
                );
            }
            let (_, rgb, dropped) = render_rgb_with_overlay_warnings(
                &scene,
                assets,
                cam,
                req.env,
                req.display_cull_distance,
                req.panorama,
            );
            (rgb, dropped)
        };
        let entity_warnings = EntityWarnings {
            overlay_layers_dropped,
            ..scene.entity_warnings
        };
        timings.render_ms = rendering.elapsed().as_millis() as u64;
        dbg_mem("after render");
        let encoding = std::time::Instant::now();
        let image = if req.webp {
            crate::webp::encode_rgb(&rgb, cam.width, cam.height, 90)?
        } else {
            encode_png(cam, &rgb)?
        };
        let preview = match req.preview {
            Some(spec) if spec.always || image.len() > spec.max_bytes => {
                make_preview(&rgb, cam.width, cam.height, spec)?
            }
            _ => None,
        };
        timings.encode_ms = encoding.elapsed().as_millis() as u64;
        timings.partial |= timings.deferred_chunks;
        Ok((image, preview, scene.warnings.clone(), entity_warnings))
    }) {
        Ok((image, preview, warnings, entity_warnings)) => WorkerResponse {
            entity_warnings,
            id: req.id.clone(),
            ok: true,
            png_base64: (!req.webp).then(|| STANDARD.encode(&image)),
            webp_base64: req.webp.then(|| STANDARD.encode(&image)),
            preview,
            error: None,
            camera: Some(cam),
            projection: req.panorama.then_some("equirectangular"),
            camera_basis: (!req.panorama).then(|| cam.basis_echo().1),
            camera_block,
            adjusted_from,
            renderer: Some(renderer),
            warnings,
            timings: Some(timings),
        },
        Err(err) => WorkerResponse::bare(req.id.clone(), Some(err)),
    }
}

fn make_preview(
    rgb: &[u8],
    w: u32,
    h: u32,
    spec: PreviewSpec,
) -> Result<Option<PreviewOut>, String> {
    let mut width = spec.width.min(w);
    while width >= 128 {
        let (pixels, pw, ph) = crate::webp::downscale_rgb(rgb, w, h, width);
        let data = crate::webp::encode_rgb(&pixels, pw, ph, spec.quality.clamp(1, 100))?;
        if data.len() <= spec.max_bytes {
            return Ok(Some(PreviewOut {
                webp_base64: STANDARD.encode(&data),
                width: pw,
                height: ph,
            }));
        }
        width = width * 2 / 3;
    }
    Ok(None)
}

/// Runs the persistent JSON-lines worker loop until EOF on `reader`.
pub fn run_stdio_loop<R: BufRead, W: Write>(
    reader: R,
    mut writer: W,
    assets: Option<&AssetPack>,
) -> std::io::Result<()> {
    let cache = SceneCache::default();
    let mut raster = raster::Cache::default();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = if let Ok(Trim { id, trim: true }) = serde_json::from_str::<Trim>(trimmed) {
            raster = raster::Cache::default();
            release_free_heap();
            WorkerResponse::bare(id, None)
        } else {
            match serde_json::from_str::<WorkerRequest>(trimmed) {
                Ok(req) => render_request(&req, &cache, assets, &mut raster),
                Err(err) => {
                    WorkerResponse::bare(String::new(), Some(format!("bad request json: {err}")))
                }
            }
        };
        serde_json::to_writer(&mut writer, &resp)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        // Hand the peak's freed pages back to the OS: CP and the worker share
        // a 512 MiB cgroup in production, and idle cached scenes + meshes must
        // leave room for CP's own work between shots.
        release_free_heap();
    }
    Ok(())
}

fn dbg_mem(at: &str) {
    if std::env::var_os("MC_RENDER_DEBUG_MEM").is_none() {
        return;
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let pick = |k: &str| {
        status
            .lines()
            .find(|l| l.starts_with(k))
            .unwrap_or("")
            .to_owned()
    };
    eprintln!("mem {at}: {} {}", pick("VmHWM"), pick("VmRSS"));
}
