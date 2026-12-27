//! A shot: a camera, a world, people in it and the light they stand in (`mc-render-gpu`).
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use serde::Deserialize;

use crate::assets::{CloudPattern, TexImage, Texel};
use crate::effects::{Effects, Lying, Picture, Prop};
use crate::ground::{Around, Ground};
use crate::math::Affine3x4;
use crate::mesh::{Finish, LEAF, Mesh, Point, Textures};
use crate::packed;
use crate::person::{Cast, HeldModel, PersonTile};
use crate::renderer::Camera;
use crate::weather::{Air, Strike, Weather};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    pub world: PathBuf,
    /// Terrain farther from the camera than this many blocks is left out.
    #[serde(default = "default_radius")]
    pub radius: f64,
    /// Size of the picture, and where a still is taken from.
    pub camera: Camera,
    /// Where the camera flies; without it the camera stands.
    #[serde(default)]
    pub flight: Vec<Key>,
    #[serde(default = "default_fps")]
    pub fps: f64,
    #[serde(default)]
    pub shutter: Shutter,
    #[serde(default)]
    pub light: Light,
    #[serde(default)]
    pub shaders: Shaders,
    /// Between two of them every number goes evenly from one to the other.
    #[serde(default)]
    pub filters: Vec<Filters>,
    #[serde(default)]
    pub weather: Weather,
    #[serde(default)]
    pub strikes: Vec<Strike>,
    #[serde(default)]
    pub actors: Vec<Actor>,
    #[serde(default)]
    pub props: Vec<Prop>,
    #[serde(default)]
    pub effects: Effects,
    #[serde(default)]
    pub broken: Vec<Broken>,
}

/// Blocks of the world that a blast takes away in the middle of a clip.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Broken {
    /// The number of the first moment without them; 0 when they are gone from the start.
    pub from: usize,
    pub blocks: Vec<[i32; 3]>,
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

/// Effects on top of plain light, each of its own strength; without any the picture is as in the game.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Shaders {
    /// How far the brighter texels of a face stand out of it.
    pub relief: f32,
    /// How much metal, polished stone, tiles and wood mirror what is around them.
    pub shine: f32,
    /// How dark it is where things meet. Traced light has it by itself.
    pub contact: f32,
    /// How bright the shafts are that the sun draws in the air.
    pub shafts: f32,
    /// Radius of the opening of the lens in blocks, which blurs what is out of focus.
    pub lens: f32,
    /// How bright the streaks are that a lens draws through fire and lamps.
    pub flare: f32,
    /// How much the exposure follows the brightness of the picture, as an eye does.
    pub adapt: f32,
    /// How soft shadows are: the radius of the sun in degrees.
    pub soft: f32,
}

impl Default for Shaders {
    fn default() -> Self {
        Self {
            relief: 0.0,
            shine: 0.0,
            contact: 0.0,
            shafts: 0.0,
            lens: 0.0,
            flare: 0.0,
            adapt: 0.0,
            soft: 0.8,
        }
    }
}

/// How the light of a frame becomes colour, from a second of the clip on.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Filters {
    pub second: f64,
    /// Stops on top of those of the light.
    pub exposure: f32,
    /// From 0 to 1.
    pub contrast: f32,
    /// 0 is grey and 1 as usual.
    pub saturation: f32,
    /// From -1, cold, to 1, warm.
    pub warmth: f32,
    /// How far shadows go to blue and lights to yellow.
    pub split: f32,
    /// How much bright places spill over their neighbours; 1 as usual.
    pub glow: f32,
    /// How much darker the corners are.
    pub corners: f32,
    pub grain: f32,
}

impl Default for Filters {
    fn default() -> Self {
        Self::from([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    }
}

impl From<[f32; 8]> for Filters {
    fn from(of: [f32; 8]) -> Self {
        let [
            exposure,
            contrast,
            saturation,
            warmth,
            split,
            glow,
            corners,
            grain,
        ] = of;
        Self {
            second: 0.0,
            exposure,
            contrast,
            saturation,
            warmth,
            split,
            glow,
            corners,
            grain,
        }
    }
}

impl Filters {
    fn numbers(&self) -> [f32; 8] {
        [
            self.exposure,
            self.contrast,
            self.saturation,
            self.warmth,
            self.split,
            self.glow,
            self.corners,
            self.grain,
        ]
    }
}

/// How long a frame gathers light, which smears whatever moves meanwhile.
///
/// People, props and effects then list every moment of every frame, one frame after another.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Shutter {
    /// The part of a frame that the shutter stays open; films keep to a half.
    pub open: f64,
    /// Moments that a frame is put together from.
    pub moments: usize,
}

impl Default for Shutter {
    fn default() -> Self {
        Self {
            open: 0.5,
            moments: 1,
        }
    }
}

/// A place on the way of the camera; between two of them it moves smoothly.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Key {
    pub second: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f64,
    pub pitch: f64,
    pub fov: f64,
    /// How many blocks ahead of the camera things are sharp, where a lens blurs the rest.
    #[serde(default)]
    pub focus: Option<f64>,
}

impl Key {
    fn numbers(&self) -> [f64; 6] {
        [self.x, self.y, self.z, self.yaw, self.pitch, self.fov]
    }
}

fn default_fps() -> f64 {
    60.0
}

fn default_radius() -> f64 {
    160.0
}

/// Shots hide people by moving them down here, where no ray gets.
const UNDER_THE_WORLD: f64 = -128.0;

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
    /// Blocks that stand until the moment they break at.
    standing: Vec<(usize, Mesh)>,
    pub lying: Lying,
    air: Air,
    cast: Cast,
    props: Vec<Arc<HeldModel>>,
    effect_images: Vec<Picture>,
}

impl Shot {
    /// A shot from a file, JSON or packed.
    pub fn read(path: &Path) -> Result<Self, String> {
        if path.extension().is_some_and(|kind| kind == "json") {
            let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            return Self::parse(&bytes);
        }
        packed::read(path)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let shot: Self = serde_json::from_slice(bytes).map_err(|e| format!("invalid shot: {e}"))?;
        shot.checked()
    }

    pub(crate) fn checked(mut self) -> Result<Self, String> {
        self.camera = self.camera.normalized();
        let shot = self;
        if shot.shutter.moments == 0 || !(0.0..=1.0).contains(&shot.shutter.open) {
            return Err("invalid shot: the shutter needs moments and opens for 0 to 1".to_owned());
        }
        if !shot.flight.is_sorted_by(|a, b| a.second < b.second) {
            return Err("invalid shot: flight goes back in time".to_owned());
        }
        if !shot.filters.is_sorted_by(|a, b| a.second <= b.second) {
            return Err("invalid shot: filters go back in time".to_owned());
        }
        Ok(shot)
    }

    /// How many frames the lists of people and effects last for.
    pub fn frames(&self) -> usize {
        let people = self.actors.iter().map(|actor| actor.person.frames.len());
        let moments = people.fold(self.effects.frames.len(), usize::max);
        (moments / self.shutter.moments).max(1)
    }

    /// The second of the clip that a moment comes at.
    pub fn second_at(&self, moment: usize) -> f64 {
        let Shutter { open, moments } = self.shutter;
        let part = (moment % moments) as f64 / moments as f64;
        ((moment / moments) as f64 + open * part) / self.fps
    }

    /// The filters at a second of the clip.
    pub fn filters_at(&self, second: f64) -> Filters {
        let next = self.filters.partition_point(|key| key.second <= second);
        let after = self.filters.get(next);
        let before = self.filters[..next].last().or(after);
        let (Some(from), Some(to)) = (before, after.or(before)) else {
            return Filters::default();
        };
        let span = to.second - from.second;
        let share = if span > 0.0 {
            ((second - from.second) / span) as f32
        } else {
            0.0
        };
        let (a, b) = (from.numbers(), to.numbers());
        Filters::from(std::array::from_fn(|i| a[i] + (b[i] - a[i]) * share))
    }

    /// How far ahead things are sharp at a moment; none when all of them are.
    pub fn focus_at(&self, moment: usize) -> Option<f64> {
        let now = self.second_at(moment);
        let next = self.flight.partition_point(|key| key.second <= now);
        let before = self.flight.get(next.checked_sub(1)?)?;
        let (from, Some(after)) = (before.focus?, self.flight.get(next)) else {
            return before.focus;
        };
        let share = (now - before.second) / (after.second - before.second);
        Some(from + (after.focus? - from) * share)
    }

    /// The camera at a moment: a cubic curve through the keys of the flight.
    ///
    /// Moments are counted through the clip, as in the lists of people, props and effects.
    pub fn camera_at(&self, moment: usize) -> Camera {
        let keys = &self.flight;
        let (Some(first), Some(last)) = (keys.first(), keys.last()) else {
            return self.camera;
        };
        let now = self.second_at(moment).clamp(first.second, last.second);
        let next = keys
            .partition_point(|k| k.second <= now)
            .min(keys.len() - 1);
        let from = next.saturating_sub(1);
        let slope = |at: usize, i: usize| {
            let (a, b) = (
                &keys[at.saturating_sub(1)],
                &keys[(at + 1).min(keys.len() - 1)],
            );
            if at == 0 || at + 1 == keys.len() {
                return 0.0;
            }
            (b.numbers()[i] - a.numbers()[i]) / (b.second - a.second)
        };
        let span = keys[next].second - keys[from].second;
        let t = if span > 0.0 {
            (now - keys[from].second) / span
        } else {
            0.0
        };
        let [x, y, z, yaw, pitch, fov] = std::array::from_fn(|i| {
            let (a, b) = (keys[from].numbers()[i], keys[next].numbers()[i]);
            let (t2, t3) = (t * t, t * t * t);
            a * (2.0 * t3 - 3.0 * t2 + 1.0)
                + b * (3.0 * t2 - 2.0 * t3)
                + slope(from, i) * span * (t3 - 2.0 * t2 + t)
                + slope(next, i) * span * (t3 - t2)
        });
        Camera {
            x,
            y,
            z,
            yaw,
            pitch,
            fov,
            ..self.camera
        }
    }
}

impl Stage {
    pub fn load(shot: &Shot, assets: Option<&Path>) -> Result<Self, String> {
        Self::on(&mut Ground::new(assets)?, shot, assets)
    }

    /// The same on ground that other shots have stood on, which is then ready at once.
    pub fn on(ground: &mut Ground, shot: &Shot, assets: Option<&Path>) -> Result<Self, String> {
        let eye = shot.camera_at(0);
        let origin = [eye.x, eye.y, eye.z].map(f64::floor);
        let Around {
            mut terrain,
            mut standing,
            mut images,
        } = ground.around(shot, eye, origin)?;
        let last = shot.frames().saturating_sub(1) * shot.shutter.moments;
        let eyes = [0, last / 2, last].map(|moment| {
            let Camera { x, y, z, .. } = shot.camera_at(moment);
            [x - origin[0], y - origin[1], z - origin[2]].map(|v| v as f32)
        });
        let air = Air::over(
            shot.weather,
            &shot.strikes,
            shot.radius,
            &eyes,
            &mut terrain,
            &mut standing,
            &mut images,
        );
        let mut clouds = Mesh::default();
        if shot.weather.clouds == 0.0
            && let Some(pattern) = ground.clouds()
        {
            add_clouds(pattern, origin, &mut clouds, &mut images);
        }
        let tiles: Vec<&PersonTile> = shot.actors.iter().map(|actor| &actor.person).collect();
        let cast = Cast::load(&tiles, assets)?;
        let props = HeldModel::load_all(shot.props.iter().map(|prop| &prop.model), assets)?;
        let effect_images = shot.effects.load()?;
        cast.register(&mut images);
        props.iter().for_each(|prop| prop.register(&mut images));
        for picture in &effect_images {
            images.id(&picture.image);
        }
        let mut lying = shot.effects.lying(&effect_images, origin, &images);
        if shot.shaders.relief > 0.0 {
            terrain.grained();
            lying.mesh.grained();
        }
        Ok(Self {
            origin,
            terrain,
            clouds,
            lying,
            images,
            standing,
            air,
            cast,
            props,
            effect_images,
        })
    }

    /// Plants that the wind moves, as they stand without it.
    pub fn resting(&self) -> Mesh {
        self.air.resting()
    }

    /// Everybody as they stand at `moment`, and what flies around them, in pieces.
    ///
    /// What came to lie still is not among them, see [`Self::lying`].
    pub fn moving(&self, shot: &Shot, moment: usize) -> Vec<Mesh> {
        let people = shot.actors.par_iter().enumerate();
        let person = |(index, actor): (usize, &Actor)| {
            let height = actor.at[1] + self.cast.shift(index, moment)[1];
            if height < UNDER_THE_WORLD {
                return None;
            }
            let [x, y, z] = std::array::from_fn(|i| actor.at[i] - self.origin[i]);
            let turn = (FACING - actor.yaw).to_radians();
            let place = Affine3x4::translation(x, y, z)
                .mul(&Affine3x4::from_axis_angle(0.0, 1.0, 0.0, turn));
            let mut mesh = Mesh::default();
            self.cast
                .add(index, moment, &place, &mut mesh, &self.images);
            Some(mesh)
        };
        let mut pieces: Vec<Mesh> = people.filter_map(person).collect();
        pieces.push(self.flying(shot, moment));
        let view = shot.camera_at(moment).basis_echo().1;
        pieces.push(self.air.moving(shot.second_at(moment), &view, self.origin));
        if shot.shaders.relief > 0.0 {
            pieces.par_iter_mut().for_each(Mesh::grained);
        }
        pieces
    }

    fn flying(&self, shot: &Shot, moment: usize) -> Mesh {
        let mut mesh = Mesh::default();
        for (_, blocks) in self.standing.iter().filter(|(from, _)| moment < *from) {
            mesh.extend(blocks);
        }
        for (prop, model) in shot.props.iter().zip(&self.props) {
            if let Some(place) = prop.place(moment, self.origin) {
                let place = place.mul(&model.size());
                model.add(&model.at_rest(), &place, &mut mesh, &self.images);
            }
        }
        if let Some(effects) = shot.effects.frames.get(moment) {
            let view = shot.camera_at(moment).basis_echo().1;
            let images = &self.images;
            effects.add(&self.effect_images, self.origin, &view, &mut mesh, images);
        }
        mesh
    }
}

/// For every actor, where their gun ends and points in each frame, as if they stood at zero and
/// faced north; empty for those without a gun.
pub fn barrels(shot: &Shot, assets: Option<&Path>) -> Result<Vec<Vec<[[f64; 3]; 2]>>, String> {
    let tiles: Vec<&PersonTile> = shot.actors.iter().map(|actor| &actor.person).collect();
    let cast = Cast::load(&tiles, assets)?;
    Ok((0..tiles.len())
        .map(|index| cast.barrels(index).unwrap_or_default())
        .collect())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Lamp;
    use crate::world::{WorldScene, WorldSceneBuilder};

    #[test]
    fn a_flight_passes_through_its_keys_and_stops_at_the_last() {
        let shot = Shot::parse(
            br#"{"world": "w", "fps": 10, "camera": {"x": 0, "y": 0, "z": 0}, "flight": [
                {"second": 0, "x": 0, "y": 5, "z": 0, "yaw": 0, "pitch": 0, "fov": 60},
                {"second": 1, "x": 4, "y": 5, "z": 0, "yaw": 90, "pitch": 0, "fov": 60},
                {"second": 3, "x": 6, "y": 5, "z": 0, "yaw": 90, "pitch": 0, "fov": 40}]}"#,
        )
        .unwrap();
        let x = |frame| shot.camera_at(frame).x;
        assert_eq!([x(0), x(10), x(30), x(99)], [0.0, 4.0, 6.0, 6.0]);
        assert!((0..30).all(|f| x(f) < x(f + 1)));
        assert_eq!(shot.camera_at(30).fov, 40.0);
    }

    #[test]
    fn broken_blocks_stand_until_their_moment() {
        let mut builder = WorldSceneBuilder::new(None);
        for x in 0..3 {
            builder.set_block_spec(x, 0, 0, "minecraft:stone").unwrap();
        }
        let mut world = builder.finish();
        let taken = world.take_blocks(&[[1, 0, 0], [1, 5, 0]]);
        assert_eq!(taken.len(), 1);
        let standing = |world: &WorldScene| [0, 1, 2].map(|x| world.block_id_at(x, 0, 0) != 0);
        assert_eq!(standing(&world), [true, false, true]);
        assert_eq!(world.alone(&taken, standing), [false, true, false]);
        world.put_blocks(&taken);
        assert_eq!(standing(&world), [true; 3]);

        let shot = Shot::parse(
            br#"{"world": "w", "camera": {"x": 0, "y": 0, "z": 0},
                "broken": [{"from": 2, "blocks": [[1, 0, 0]]}]}"#,
        )
        .unwrap();
        let mut stage = Stage {
            origin: [0.0; 3],
            terrain: Mesh::default(),
            clouds: Mesh::default(),
            images: Textures::default(),
            lying: Lying::default(),
            standing: Vec::new(),
            air: Air::default(),
            cast: Cast::load(&[], None).unwrap(),
            props: Vec::new(),
            effect_images: Vec::new(),
        };
        let mut block = Mesh::default();
        let lamp = Lamp {
            center: [0.0; 3],
            color: [1.0; 3],
        };
        block.lamps.push(lamp);
        stage.standing.push((shot.broken[0].from, block));
        assert_eq!(
            [0, 1, 2, 9].map(|moment| {
                let pieces = stage.moving(&shot, moment);
                pieces.iter().map(|piece| piece.lamps.len()).sum::<usize>()
            }),
            [1, 1, 0, 0]
        );
    }

    #[test]
    fn a_gun_on_its_own_is_as_large_as_its_scale_says() {
        let folder = std::env::temp_dir().join(format!("mc-render-prop-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (geo, texture) = (folder.join("gun.json"), folder.join("gun.png"));
        std::fs::write(
            &geo,
            r#"{"format_version": "1.12.0", "minecraft:geometry": [{
                "description": {"identifier": "geometry.gun", "texture_width": 16, "texture_height": 16},
                "bones": [{"name": "gun", "pivot": [0, 0, 0],
                    "cubes": [{"origin": [-1, 0, -16], "size": [2, 2, 32], "uv": [0, 0]}]}]}]}"#,
        )
        .unwrap();
        let mut picture = png::Encoder::new(std::fs::File::create(&texture).unwrap(), 1, 1);
        picture.set_color(png::ColorType::Rgba);
        let mut picture = picture.write_header().unwrap();
        picture.write_image_data(&[255; 4]).unwrap();
        picture.finish().unwrap();
        let length = |scale: f64| {
            let shot = serde_json::json!({
                "world": "w", "camera": {"x": 0, "y": 0, "z": 0},
                "props": [{"model": {"gun": {"geo": geo, "texture": texture, "scale": scale}},
                    "frames": [[0, 0, 0, 0, 0, 0]]}],
            });
            let shot = Shot::parse(shot.to_string().as_bytes()).unwrap();
            let models = shot.props.iter().map(|prop| &prop.model);
            let props = HeldModel::load_all(models, None).unwrap();
            let mut images = Textures::default();
            props.iter().for_each(|prop| prop.register(&mut images));
            let stage = Stage {
                origin: [0.0; 3],
                terrain: Mesh::default(),
                clouds: Mesh::default(),
                images,
                lying: Lying::default(),
                standing: Vec::new(),
                air: Air::default(),
                cast: Cast::load(&[], None).unwrap(),
                props,
                effect_images: Vec::new(),
            };
            let pieces = stage.moving(&shot, 0);
            let along = pieces
                .iter()
                .flat_map(|piece| piece.solid.corners.iter().flatten())
                .map(|corner| corner[2]);
            along.clone().fold(f32::MIN, f32::max) - along.fold(f32::MAX, f32::min)
        };
        let (whole, smaller) = (length(1.0), length(0.6));
        std::fs::remove_dir_all(&folder).unwrap();
        assert!((whole - 2.0).abs() < 1e-3, "{whole}");
        assert!((smaller - 1.2).abs() < 1e-3, "{smaller}");
    }

    #[test]
    fn the_focus_follows_the_keys_of_a_flight() {
        let shot = Shot::parse(
            br#"{"world": "w", "fps": 10, "camera": {"x": 0, "y": 0, "z": 0}, "flight": [
                {"second": 0, "x": 0, "y": 5, "z": 0, "yaw": 0, "pitch": 0, "fov": 60, "focus": 2},
                {"second": 1, "x": 4, "y": 5, "z": 0, "yaw": 0, "pitch": 0, "fov": 60, "focus": 6},
                {"second": 2, "x": 4, "y": 5, "z": 0, "yaw": 0, "pitch": 0, "fov": 60}]}"#,
        )
        .unwrap();
        assert_eq!(
            [0, 5, 15].map(|at| shot.focus_at(at)),
            [Some(2.0), Some(4.0), None]
        );
    }

    #[test]
    fn filters_change_evenly_from_key_to_key() {
        let shot = Shot::parse(
            br#"{"world": "w", "camera": {"x": 0, "y": 0, "z": 0}, "filters": [
                {"second": 1, "saturation": 1}, {"second": 3, "saturation": 0, "grain": 1}]}"#,
        )
        .unwrap();
        let at = |second| {
            let now = shot.filters_at(second);
            [now.saturation, now.grain]
        };
        assert_eq!(
            [0.0, 2.0, 9.0].map(at),
            [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]
        );
    }

    #[test]
    fn an_open_shutter_splits_a_frame_into_moments() {
        let shot = Shot::parse(
            br#"{"world": "w", "fps": 10, "shutter": {"open": 0.5, "moments": 4},
                "camera": {"x": 0, "y": 0, "z": 0}, "flight": [
                {"second": 0, "x": 0, "y": 5, "z": 0, "yaw": 0, "pitch": 0, "fov": 60},
                {"second": 1, "x": 4, "y": 5, "z": 0, "yaw": 0, "pitch": 0, "fov": 60},
                {"second": 2, "x": 8, "y": 5, "z": 0, "yaw": 0, "pitch": 0, "fov": 60}]}"#,
        )
        .unwrap();
        let x = |moment| shot.camera_at(moment).x;
        assert_eq!(x(10 * 4), 4.0);
        let (step, pause) = (x(43) - x(42), x(44) - x(43));
        assert!(step > 0.0 && pause > 4.0 * step, "{step} {pause}");
    }
}
