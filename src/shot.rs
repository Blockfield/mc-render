//! A shot: a camera, a world, people in it and the light they stand in (`mc-render-gpu`).
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;

use crate::assets::{AssetPack, CloudPattern, TexImage, Texel};
use crate::math::Affine3x4;
use crate::mesh::{Finish, LEAF, Mesh, Point, Textures};
use crate::person::{Cast, PersonTile};
use crate::renderer::{Camera, raster};
use crate::world::load_world;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    pub world: PathBuf,
    /// Terrain farther from the camera than this many blocks is left out.
    #[serde(default = "default_radius")]
    pub radius: f64,
    pub camera: Camera,
    #[serde(default)]
    pub light: Light,
    #[serde(default)]
    pub actors: Vec<Actor>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Actor {
    /// Where the feet stand, in blocks of the world.
    pub at: [f64; 3],
    /// Which way the person faces, as the yaw of a player.
    #[serde(default)]
    pub yaw: f64,
    pub person: PersonTile,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Light {
    /// Where the sun is seen from the ground: yaw of a player and degrees over the horizon.
    pub sun: [f64; 2],
    /// How much haze one block of air holds near the ground.
    pub haze: f32,
    /// Stops of exposure on top of the measured one.
    pub exposure: f32,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            sun: [135.0, 38.0],
            haze: 0.0010,
            exposure: 0.0,
        }
    }
}

fn default_radius() -> f64 {
    160.0
}

/// Vanilla people face north, which is yaw 180.
const FACING: f64 = 180.0;

const CLOUD_CELL: i32 = 12;
const CLOUD_HEIGHT: [f64; 2] = [192.33, 196.33];
/// How far around the camera clouds are drawn, in cells.
const CLOUD_REACH: i32 = 64;

/// The triangles of a shot around `origin`, still parts and moving parts apart.
pub struct Stage {
    pub origin: [f64; 3],
    pub terrain: Mesh,
    /// Clouds of the game; they cast no shadow, so a shot never darkens by surprise.
    pub clouds: Mesh,
    pub images: Textures,
    cast: Cast,
}

impl Shot {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut shot: Self =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid shot: {e}"))?;
        shot.camera = shot.camera.normalized();
        Ok(shot)
    }
}

impl Stage {
    pub fn load(shot: &Shot, assets: Option<&Path>) -> Result<Self, String> {
        let pack = assets.map(AssetPack::open).transpose()?;
        let world = load_world(&shot.world, pack.as_ref())?;
        let eye = shot.camera;
        let origin = [eye.x, eye.y, eye.z].map(f64::floor);
        let mut terrain = Mesh::default();
        let mut images = Textures::default();
        raster::terrain(&world, eye, shot.radius, origin, &mut terrain, &mut images);
        let mut clouds = Mesh::default();
        if let Some(pattern) = pack.as_ref().and_then(|pack| pack.clouds.as_ref()) {
            add_clouds(pattern, origin, &mut clouds, &mut images);
        }
        let tiles: Vec<&PersonTile> = shot.actors.iter().map(|actor| &actor.person).collect();
        Ok(Self {
            origin,
            terrain,
            clouds,
            images,
            cast: Cast::load(&tiles, assets)?,
        })
    }

    /// Everybody as they stand in `frame`.
    pub fn people(&mut self, shot: &Shot, frame: usize) -> Mesh {
        let mut mesh = Mesh::default();
        for (index, actor) in shot.actors.iter().enumerate() {
            let [x, y, z] = std::array::from_fn(|i| actor.at[i] - self.origin[i]);
            let turn = (FACING - actor.yaw).to_radians();
            let place = Affine3x4::translation(x, y, z)
                .mul(&Affine3x4::from_axis_angle(0.0, 1.0, 0.0, turn));
            self.cast
                .add(index, frame, &place, &mut mesh, &mut self.images);
        }
        mesh
    }
}

fn add_clouds(pattern: &CloudPattern, origin: [f64; 3], into: &mut Mesh, images: &mut Textures) {
    let white = Arc::new(TexImage {
        w: 1,
        h: 1,
        pix: vec![Texel {
            r: 250,
            g: 250,
            b: 250,
            a: 255,
        }],
        has_transparent: false,
        has_translucent: false,
        mips: Default::default(),
    });
    let id = images.id(&white);
    let finish = Finish {
        flags: LEAF,
        ..Finish::default()
    };
    let center = [origin[0], origin[2]].map(|v| (v as i32).div_euclid(CLOUD_CELL));
    let [low, high] = CLOUD_HEIGHT.map(|y| (y - origin[1]) as f32);
    for cx in center[0] - CLOUD_REACH..=center[0] + CLOUD_REACH {
        for cz in center[1] - CLOUD_REACH..=center[1] + CLOUD_REACH {
            if !pattern.is_solid(cx, cz) {
                continue;
            }
            let start =
                |cell: i32, axis: usize| (f64::from(cell * CLOUD_CELL) - origin[axis]) as f32;
            let (x0, z0) = (start(cx, 0), start(cz, 2));
            let (x1, z1) = (x0 + CLOUD_CELL as f32, z0 + CLOUD_CELL as f32);
            let mut side = |corners: [Point; 4], normal: Point| {
                into.polygon(&corners, &[[0.0; 2]; 4], normal, (id, &white), finish);
            };
            for (y, up) in [(low, -1.0), (high, 1.0)] {
                side(
                    [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]],
                    [0.0, up, 0.0],
                );
            }
            for (x, out) in [(x0, -1), (x1, 1)] {
                if !pattern.is_solid(cx + out, cz) {
                    side(
                        [[x, low, z0], [x, high, z0], [x, high, z1], [x, low, z1]],
                        [out as f32, 0.0, 0.0],
                    );
                }
            }
            for (z, out) in [(z0, -1), (z1, 1)] {
                if !pattern.is_solid(cx, cz + out) {
                    side(
                        [[x0, low, z], [x1, low, z], [x1, high, z], [x0, high, z]],
                        [0.0, 0.0, out as f32],
                    );
                }
            }
        }
    }
}
