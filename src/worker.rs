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
use crate::renderer::{Camera, CameraBasisEcho, render_png_with_overlay_warnings};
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
    #[serde(flatten)]
    camera: Camera,
    #[serde(flatten)]
    env: Environment,
}

impl From<RawRequest> for WorkerRequest {
    fn from(raw: RawRequest) -> Self {
        Self {
            id: raw.id,
            package_path: raw.package_path,
            map_id: raw.map_id,
            camera: raw.camera.camera,
            env: raw.camera.env,
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerResponse {
    #[serde(skip_serializing_if = "EntityWarnings::is_empty")]
    pub entity_warnings: EntityWarnings,
    pub id: String,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub png_base64: Option<String>,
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
    if req.package_path.trim().is_empty() {
        return WorkerResponse {
            entity_warnings: EntityWarnings::default(),
            id: req.id.clone(),
            ok: false,
            png_base64: None,
            error: Some("packagePath is required".to_owned()),
            camera: None,
            camera_basis: None,
            warnings: Vec::new(),
        };
    }
    let path = Path::new(&req.package_path);
    // Echo the normalized camera and basis so callers reconstruct pixel rays
    // from exactly what was rendered (clamped width/height/FOV/pitch).
    let (cam, basis) = req.camera.basis_echo();
    match cache.get(path, assets).and_then(|scene| {
        let (png, overlay_layers_dropped) =
            render_png_with_overlay_warnings(&scene, assets, cam, req.env)?;
        let entity_warnings = EntityWarnings {
            overlay_layers_dropped,
            ..scene.entity_warnings
        };
        Ok((png, scene.warnings.clone(), entity_warnings))
    }) {
        Ok((png, warnings, entity_warnings)) => WorkerResponse {
            entity_warnings,
            id: req.id.clone(),
            ok: true,
            png_base64: Some(STANDARD.encode(png)),
            error: None,
            camera: Some(cam),
            camera_basis: Some(basis),
            warnings,
        },
        Err(err) => WorkerResponse {
            entity_warnings: EntityWarnings::default(),
            id: req.id.clone(),
            ok: false,
            png_base64: None,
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
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<WorkerRequest>(trimmed) {
            Ok(req) => handle_request(&req, &cache, assets),
            Err(err) => WorkerResponse {
                entity_warnings: EntityWarnings::default(),
                id: String::new(),
                ok: false,
                png_base64: None,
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
