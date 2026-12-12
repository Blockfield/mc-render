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
use crate::renderer::{Camera, CameraBasisEcho, raster, render_png_with_overlay_warnings};
use crate::sky::Environment;
use crate::world::{EntityWarnings, SceneCache};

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
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawRequest {
    id: String,
    package_path: String,
    #[serde(default)]
    map_id: String,
    camera: RawCamera,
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
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera: Option<Camera>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_basis: Option<CameraBasisEcho>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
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
        return WorkerResponse {
            projection: None,
            camera_block: None,
            adjusted_from: None,
            renderer: None,
            entity_warnings: EntityWarnings::default(),
            id: req.id.clone(),
            ok: false,
            png_base64: None,
            webp_base64: None,
            error: Some("packagePath is required".to_owned()),
            camera: None,
            camera_basis: None,
            warnings: Vec::new(),
        };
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
    match cache.get(path, assets).and_then(|scene| {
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
        let (png, overlay_layers_dropped) = if req.raster
            && let Some(result) = raster.render(
                &scene,
                assets,
                cam,
                req.env,
                req.display_cull_distance,
                req.panorama,
            ) {
            renderer = "raster";
            (result?, 0)
        } else {
            render_png_with_overlay_warnings(
                &scene,
                assets,
                cam,
                req.env,
                req.display_cull_distance,
                req.panorama,
            )?
        };
        let entity_warnings = EntityWarnings {
            overlay_layers_dropped,
            ..scene.entity_warnings
        };
        let image = if req.webp {
            crate::webp::encode(&png, 90)?
        } else {
            png
        };
        Ok((image, scene.warnings.clone(), entity_warnings))
    }) {
        Ok((image, warnings, entity_warnings)) => WorkerResponse {
            entity_warnings,
            id: req.id.clone(),
            ok: true,
            png_base64: (!req.webp).then(|| STANDARD.encode(&image)),
            webp_base64: req.webp.then(|| STANDARD.encode(&image)),
            error: None,
            camera: Some(cam),
            projection: req.panorama.then_some("equirectangular"),
            camera_basis: (!req.panorama).then(|| cam.basis_echo().1),
            camera_block,
            adjusted_from,
            renderer: Some(renderer),
            warnings,
        },
        Err(err) => WorkerResponse {
            projection: None,
            camera_block: None,
            adjusted_from: None,
            renderer: None,
            entity_warnings: EntityWarnings::default(),
            id: req.id.clone(),
            ok: false,
            png_base64: None,
            webp_base64: None,
            error: Some(err),
            camera: None,
            camera_basis: None,
            warnings: Vec::new(),
        },
    }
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
        let resp = match serde_json::from_str::<WorkerRequest>(trimmed) {
            Ok(req) => render_request(&req, &cache, assets, &mut raster),
            Err(err) => WorkerResponse {
                projection: None,
                camera_block: None,
                adjusted_from: None,
                renderer: None,
                entity_warnings: EntityWarnings::default(),
                id: String::new(),
                ok: false,
                png_base64: None,
                webp_base64: None,
                error: Some(format!("bad request json: {err}")),
                camera: None,
                camera_basis: None,
                warnings: Vec::new(),
            },
        };
        serde_json::to_writer(&mut writer, &resp)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    Ok(())
}
