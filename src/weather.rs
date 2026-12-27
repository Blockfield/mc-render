//! Rain, snow, wet and white ground, and plants in the wind.
use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;

use crate::assets::{TexImage, Texel};
use crate::mesh::{Finish, LEAF, Lamp, Mesh, OPEN, PUFF, Point, Textures, Triangles, WATER};
use crate::renderer::CameraBasisEcho;

/// What the sky does during a shot; every share is 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Weather {
    /// How much of the sky is grey, which also hides the sun.
    pub clouds: f32,
    /// How much rain falls.
    pub rain: f32,
    /// How much snow falls.
    pub snow: f32,
    /// How wet the ground is under the open sky.
    pub wet: f32,
    /// How much of the ground under the open sky is white.
    pub white: f32,
    /// How dark a storm makes the sky.
    pub dark: f32,
    /// Blocks a second towards x and z.
    pub wind: [f64; 2],
}

/// A lightning.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Strike {
    /// The second of the clip that it strikes at; it may be before the first frame.
    pub second: f64,
    /// Where it meets the ground.
    pub at: [f64; 3],
    /// How brightly it lights the sky, 1 for one nearby.
    pub power: f32,
}

/// Flickers of a lightning: seconds after the first, and how bright they are.
const FLICKERS: [(f64, f64); 4] = [(0.0, 1.0), (0.07, 0.45), (0.16, 0.85), (0.24, 0.3)];
/// How fast a flicker dies, a second.
const DIES: f64 = 16.0;
/// How high a lightning begins, its joints, and half of its width, in blocks.
const BOLT_HIGH: f64 = 140.0;
const BOLT_JOINTS: usize = 56;
const BOLT_WIDE: f64 = 0.12;

impl Strike {
    /// How bright it is at a second.
    pub fn power(&self, second: f64) -> f32 {
        let since = second - self.second;
        let lit = FLICKERS.iter().filter(|(from, _)| since >= *from);
        let sum: f64 = lit
            .map(|(from, bright)| bright * (-(since - from) * DIES).exp())
            .sum();
        self.power * sum as f32
    }

    /// The ends of all pieces of its way, each with its share of the width.
    fn pieces(&self) -> Vec<([[f64; 3]; 2], f64)> {
        let seed = (self.at[0] * 7.0 + self.at[2] * 13.0 + self.second * 101.0).abs() as usize;
        let trunk = way(self.at, BOLT_JOINTS, [0.0, 1.0, 0.0], seed);
        let mut pieces: Vec<_> = pairs(&trunk).map(|ends| (ends, 1.0)).collect();
        for (joint, from) in trunk.iter().enumerate().skip(BOLT_JOINTS / 4) {
            let [a, b, c] = lots(seed + joint, 1);
            if c > 0.2 {
                continue;
            }
            let lean = [(a - 0.5) * 2.6, -0.75, (b - 0.5) * 2.6];
            let branch = way(*from, 4 + joint / 4, lean, seed + joint * 31);
            pieces.extend(pairs(&branch).map(|ends| (ends, 0.4)));
        }
        pieces
    }
}

/// A jagged way of so many joints that mostly leads towards `lean`.
fn way(from: [f64; 3], joints: usize, lean: [f64; 3], seed: usize) -> Vec<[f64; 3]> {
    let step = BOLT_HIGH / BOLT_JOINTS as f64;
    let mut at = from;
    let mut all = vec![at];
    for joint in 0..joints {
        let [a, b, c] = lots(seed + joint, 0);
        let aside = [(a - 0.5) * 1.5, (b - 0.5) * 0.3, (c - 0.5) * 1.5];
        at = std::array::from_fn(|i| at[i] + (lean[i] + aside[i]) * step);
        all.push(at);
    }
    all
}

fn pairs(way: &[[f64; 3]]) -> impl Iterator<Item = [[f64; 3]; 2]> + '_ {
    way.windows(2).map(|ends| [ends[0], ends[1]])
}

/// A kind of thing that falls: how many there are around the eye at most, how far to the sides and
/// up and down, and how fast they fall.
struct Fall {
    count: usize,
    reach: [f64; 2],
    speed: f64,
}

const RAIN: Fall = Fall {
    count: 22000,
    reach: [22.0, 13.0],
    speed: 22.0,
};
const SNOW: Fall = Fall {
    count: 9000,
    reach: [18.0, 10.0],
    speed: 1.7,
};
/// Leaves torn off the trees.
const LEAVES: Fall = Fall {
    count: 420,
    reach: [18.0, 7.0],
    speed: 1.2,
};
const LEAF_SIZE: f64 = 0.06;
/// The wind that tears off the first leaves, and the one that tears off the most, in blocks a second.
const TEARS: [f64; 2] = [7.0, 18.0];
/// Nothing falls so close to the eye that it would cover the picture.
const NEAREST: f64 = 1.3;
/// Half of the length and width of a drop on its way, and how dense it is.
const DROP: [f64; 2] = [0.42, 0.008];
const DROP_DENSE: f32 = 0.55;
/// Seconds that a splash lasts, and half of its size at the end.
const SPLASH: f64 = 0.14;
const SPLASH_SIZE: f64 = 0.06;
const FLAKE_SIZE: f64 = 0.022;
/// How far from the camera plants and crowns of trees move, in blocks.
const SWAYS: f32 = 40.0;
/// How far a crown goes in a wind of one block a second, and at most.
const CROWN_BEND: f32 = 0.008;
const CROWN_FARTHEST: f32 = 0.13;
/// Light of a lightning on what is near it, and how high over the ground it comes from.
const BOLT_LIGHT: f32 = 900.0;
const BOLT_LIGHT_HIGH: f64 = 18.0;
/// How far the top of a block high plant goes in a wind of one block a second, and at most.
const BEND: f32 = 0.012;
const FARTHEST: f32 = 0.16;

/// What a shot has of the weather besides the light.
#[derive(Default)]
pub(crate) struct Air {
    weather: Weather,
    tops: Tops,
    strikes: Vec<Strike>,
    plants: Plants,
    crowns: Crowns,
    pictures: Option<[(u32, Arc<TexImage>); 5]>,
}

impl Air {
    /// Marks what lies under the open sky and takes plants near `eyes` out of the terrain.
    pub fn over(
        weather: Weather,
        strikes: &[Strike],
        radius: f64,
        eyes: &[Point],
        terrain: &mut Mesh,
        standing: &mut [(usize, Mesh)],
        images: &mut Textures,
    ) -> Self {
        if weather == Weather::default() && strikes.is_empty() {
            return Self::default();
        }
        let mut tops = Tops::new(radius);
        tops.raise(terrain);
        let still_there = standing.iter().filter(|(from, _)| *from > 0);
        still_there.for_each(|(_, mesh)| tops.raise(mesh));
        tops.mark(terrain);
        standing.iter_mut().for_each(|(_, mesh)| tops.mark(mesh));
        let windy = weather.wind != [0.0; 2];
        Self {
            plants: if windy {
                Plants::near(eyes, &mut terrain.pierced)
            } else {
                Plants::default()
            },
            crowns: if windy {
                Crowns::near(eyes, terrain)
            } else {
                Crowns::default()
            },
            strikes: strikes.to_vec(),
            pictures: Some([drop(), splash(), flake(), leaf(), bolt()].map(|image| {
                let image = Arc::new(image);
                (images.id(&image), image)
            })),
            weather,
            tops,
        }
    }

    /// What it takes out of the terrain, as it stands without wind.
    pub fn resting(&self) -> Mesh {
        let mut mesh = Mesh::default();
        mesh.pierced.extend(&self.plants.parts);
        mesh.pierced.extend(&self.crowns.parts);
        mesh
    }

    /// Everything the weather moves, `second` seconds into the clip.
    pub fn moving(&self, second: f64, view: &CameraBasisEcho, origin: [f64; 3]) -> Mesh {
        let mut mesh = Mesh {
            pierced: self.plants.bent(self.weather.wind, second as f32),
            ..Mesh::default()
        };
        mesh.pierced
            .extend(&self.crowns.swung(self.weather.wind, second as f32));
        let Some([drop, splash, flake, leaf, bolt]) = &self.pictures else {
            return mesh;
        };
        let wind = self.weather.wind;
        let eye: [f64; 3] = std::array::from_fn(|i| view.eye[i] - origin[i]);
        let falling = |dense| Finish {
            flags: PUFF,
            tint: [0.86, 0.91, 1.0],
            gloss: dense,
            ..Finish::default()
        };
        let put = |mesh: &mut Mesh, at: [f64; 3], sides: [[f64; 3]; 2], finish, picture| {
            let (id, image): &(u32, Arc<TexImage>) = picture;
            let [across, up] = sides;
            let corners = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]].map(|[u, v]: [f64; 2]| {
                std::array::from_fn(|i| (at[i] + across[i] * u + up[i] * v) as f32)
            });
            let uvs = [[0., 1.], [1., 1.], [1., 0.], [0., 0.]];
            let normal = cross(across, up).map(|v| v as f32 * 1e4);
            mesh.polygon(&corners, &uvs, normal, (*id, image), finish);
        };
        let scaled = |way: [f64; 3], by: f64| way.map(|v| v * by);
        let flight = [wind[0], -RAIN.speed, wind[1]];
        let long = dot(flight, flight).sqrt();
        for number in 0..RAIN.around(self.weather.rain) {
            let at = RAIN.place(number, second, wind, eye, origin);
            let top = self.tops.at(at[0], at[2]);
            let since = (top - at[1] + DROP[0]) / RAIN.speed;
            if since < 0.0 {
                let side = cross(flight, std::array::from_fn(|i| eye[i] - at[i]));
                let wide = dot(side, side).sqrt().max(1e-6);
                let sides = [
                    scaled(side, DROP[1] / wide),
                    scaled(flight, -DROP[0] / long),
                ];
                put(&mut mesh, at, sides, falling(DROP_DENSE), drop);
            } else if since < SPLASH {
                let part = since / SPLASH;
                let size = SPLASH_SIZE * (0.35 + 0.65 * part);
                let at = [at[0], top + size, at[2]];
                let sides = [scaled(view.right, size), [0.0, size, 0.0]];
                put(
                    &mut mesh,
                    at,
                    sides,
                    falling(0.6 * (1.0 - part as f32)),
                    splash,
                );
            }
        }
        for number in 0..SNOW.around(self.weather.snow) {
            let mut at = SNOW.place(number, second, wind, eye, origin);
            let [a, b, c] = lots(number, 1);
            at[0] += 0.25 * (second * (1.0 + a) + b * 40.0).sin();
            at[2] += 0.25 * (second * (1.0 + b) + c * 40.0).cos();
            if at[1] > self.tops.at(at[0], at[2]) {
                let size = FLAKE_SIZE * (0.6 + 0.8 * c);
                let sides = [scaled(view.right, size), scaled(view.up, size)];
                put(&mut mesh, at, sides, falling(0.95), flake);
            }
        }
        let gale = ((wind[0].hypot(wind[1]) - TEARS[0]) / (TEARS[1] - TEARS[0])).clamp(0.0, 1.0);
        for number in 0..LEAVES.around(gale as f32) {
            let mut at = LEAVES.place(number, second, wind, eye, origin);
            let [a, b, c] = lots(number, 1);
            at[1] += 0.5 * (second * (2.0 + 2.0 * a) + b * 40.0).sin();
            if at[1] < self.tops.at(at[0], at[2]) + 0.05 {
                continue;
            }
            let size = LEAF_SIZE * (0.6 + 0.8 * c);
            let turn = second * (4.0 + 5.0 * b) + a * 40.0;
            let across = [turn.cos(), 0.0, turn.sin()];
            let tilt = second * (3.0 + 4.0 * a) + c * 40.0;
            let along = [
                -turn.sin() * tilt.cos(),
                tilt.sin(),
                turn.cos() * tilt.cos(),
            ];
            let finish = Finish {
                flags: LEAF,
                tint: [0.25 + 0.35 * a as f32, 0.36 + 0.12 * b as f32, 0.12],
                ..Finish::default()
            };
            let sides = [scaled(across, size), scaled(along, size)];
            put(&mut mesh, at, sides, finish, leaf);
        }
        for strike in &self.strikes {
            let power = strike.power(second);
            if power < 0.02 {
                continue;
            }
            for ([from, to], wide) in strike.pieces() {
                let middle = std::array::from_fn(|i| (from[i] + to[i]) / 2.0 - origin[i]);
                let half: [f64; 3] = std::array::from_fn(|i| (from[i] - to[i]) / 2.0);
                let side = cross(half, std::array::from_fn(|i| eye[i] - middle[i]));
                let long = dot(side, side).sqrt().max(1e-6);
                let finish = Finish {
                    flags: PUFF,
                    tint: [0.72, 0.8, 1.0],
                    emission: 1.0 + 9.0 * power,
                    gloss: power.min(1.0),
                };
                let sides = [scaled(side, BOLT_WIDE * wide / long), half];
                put(&mut mesh, middle, sides, finish, bolt);
            }
            let mut center: Point = std::array::from_fn(|i| (strike.at[i] - origin[i]) as f32);
            center[1] += BOLT_LIGHT_HIGH as f32;
            mesh.lamps.push(Lamp {
                center,
                color: [0.75, 0.85, 1.0].map(|v| v * BOLT_LIGHT * power),
            });
        }
        mesh
    }
}

impl Fall {
    fn around(&self, share: f32) -> usize {
        (self.count as f32 * share.clamp(0.0, 1.0)) as usize
    }

    /// Where one of them is, counted from `origin`. They stand still in the world when the eye moves, and one that
    /// is left behind comes in again on the other side.
    fn place(
        &self,
        number: usize,
        second: f64,
        wind: [f64; 2],
        eye: [f64; 3],
        origin: [f64; 3],
    ) -> [f64; 3] {
        let speed = [wind[0], -self.speed, wind[1]];
        let reach = [self.reach[0], self.reach[1], self.reach[0]];
        let start = lots(number, 0);
        let at: [f64; 3] = std::array::from_fn(|i| {
            let wide = 2.0 * reach[i];
            let from = eye[i] - reach[i];
            from + (start[i] * wide + speed[i] * second - origin[i] - from).rem_euclid(wide)
        });
        let away: [f64; 3] = std::array::from_fn(|i| at[i] - eye[i]);
        if dot(away, away) < NEAREST * NEAREST {
            return [at[0], f64::MIN, at[2]];
        }
        at
    }
}

/// Three numbers from 0 to 1 that always belong to the same thing.
fn lots(number: usize, of: u64) -> [f64; 3] {
    [0, 1, 2].map(|part| {
        let mut v = (number as u64 * 6 + of * 3 + part).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (v >> 40) as f64 / (1u64 << 24) as f64
    })
}

/// How high the highest thing is over every block around the origin.
#[derive(Default)]
struct Tops {
    reach: i32,
    heights: Vec<f32>,
}

impl Tops {
    fn new(radius: f64) -> Self {
        let reach = radius.ceil() as i32 + 16;
        Self {
            reach,
            heights: vec![f32::MIN; (4 * reach * reach) as usize],
        }
    }

    fn number(&self, x: i32, z: i32) -> Option<usize> {
        let inside = |v: i32| (-self.reach..self.reach).contains(&v);
        (inside(x) && inside(z))
            .then(|| ((x + self.reach) * 2 * self.reach + z + self.reach) as usize)
    }

    fn at(&self, x: f64, z: f64) -> f64 {
        let number = self.number(x.floor() as i32, z.floor() as i32);
        number.map_or(f64::from(f32::MIN), |i| f64::from(self.heights[i]))
    }

    fn raise(&mut self, mesh: &Mesh) {
        for part in [&mesh.solid, &mesh.pierced] {
            for (corners, surface) in part.corners.iter().zip(&part.surfaces) {
                if surface.normal[1] < 0.5 {
                    continue;
                }
                let ends = |axis: usize| {
                    let of = corners.map(|corner| corner[axis]);
                    let low = of.into_iter().fold(f32::MAX, f32::min) + 0.01;
                    let high = of.into_iter().fold(f32::MIN, f32::max) - 0.01;
                    low.floor() as i32..=high.floor() as i32
                };
                let height = corners.iter().map(|c| c[1]).fold(f32::MIN, f32::max);
                for x in ends(0) {
                    for z in ends(2) {
                        if let Some(i) = self.number(x, z) {
                            self.heights[i] = self.heights[i].max(height);
                        }
                    }
                }
            }
        }
    }

    /// Marks faces that look up and have nothing above them.
    fn mark(&self, mesh: &mut Mesh) {
        for part in [&mut mesh.solid, &mut mesh.pierced] {
            let Triangles { corners, surfaces } = part;
            let faces = surfaces.par_iter_mut().zip(corners.par_iter());
            faces.for_each(|(surface, corners)| {
                if surface.normal[1] < 0.5 || surface.flags & WATER != 0 {
                    return;
                }
                let middle =
                    [0, 1, 2].map(|i| f64::from(corners.iter().map(|c| c[i]).sum::<f32>()) / 3.0);
                if middle[1] > self.at(middle[0], middle[2]) - 0.05 {
                    surface.flags |= OPEN;
                }
            });
        }
    }
}

/// Grass, flowers and the like: triangles that stand across their block, with the height they grow from.
#[derive(Default)]
struct Plants {
    parts: Triangles,
    roots: Vec<f32>,
}

impl Plants {
    fn near(eyes: &[Point], pierced: &mut Triangles) -> Self {
        let cell = |corners: &[Point; 3]| {
            [0, 1, 2].map(|i| (corners.iter().map(|c| c[i]).sum::<f32>() / 3.0).floor() as i32)
        };
        let is_plant = |corners: &[Point; 3], normal: &Point| {
            let near = |eye: &Point| {
                let away = [0, 1, 2].map(|i| corners[0][i] - eye[i]);
                away.iter().map(|v| v * v).sum::<f32>() < SWAYS * SWAYS
            };
            normal[0].abs() > 0.3 && normal[2].abs() > 0.3 && eyes.iter().any(near)
        };
        let mut plants = Self::default();
        let mut stays = Triangles::default();
        for (corners, surface) in pierced.corners.iter().zip(&pierced.surfaces) {
            let into = if is_plant(corners, &surface.normal) {
                &mut plants.parts
            } else {
                &mut stays
            };
            into.corners.push(*corners);
            into.surfaces.push(*surface);
        }
        *pierced = stays;
        let cells: FxHashSet<[i32; 3]> = plants.parts.corners.iter().map(cell).collect();
        let mut known: FxHashMap<[i32; 3], f32> = FxHashMap::default();
        let roots = plants.parts.corners.iter().map(|corners| {
            let own = cell(corners);
            *known.entry(own).or_insert_with(|| {
                let [x, mut y, z] = own;
                while cells.contains(&[x, y - 1, z]) {
                    y -= 1;
                }
                y as f32
            })
        });
        plants.roots = roots.collect();
        plants
    }

    fn bent(&self, wind: [f64; 2], second: f32) -> Triangles {
        let [wx, wz] = wind.map(|v| v as f32);
        let force = (wx * wx + wz * wz).sqrt();
        if force == 0.0 {
            return Triangles::default();
        }
        let way = [wx / force, wz / force];
        let reach = (force * BEND).min(FARTHEST);
        let quick = 1.0 + 0.12 * force;
        let bend = |corner: &Point, root: f32| {
            let [x, y, z] = *corner;
            let along = x * way[0] + z * way[1];
            let gust = (second * quick - along * 0.35).sin();
            let shiver = (second * quick * 3.7 + x * 2.1 + z * 1.3).sin();
            let height = (y - root).max(0.0);
            let far = reach * height * (0.6 + 0.7 * gust + 0.35 * shiver);
            [
                x + way[0] * far,
                y - far * far * 0.5 / height.max(0.2),
                z + way[1] * far,
            ]
        };
        let corners = self.parts.corners.par_iter().zip(&self.roots);
        Triangles {
            corners: corners
                .map(|(corners, root)| corners.map(|corner| bend(&corner, *root)))
                .collect(),
            surfaces: self.parts.surfaces.clone(),
        }
    }
}

/// Leaves of trees, and how much of the swing each of their corners takes, less towards the last that swing.
#[derive(Default)]
struct Crowns {
    parts: Triangles,
    shares: Vec<[f32; 3]>,
}

impl Crowns {
    fn near(eyes: &[Point], terrain: &mut Mesh) -> Self {
        let share = |corner: &Point| {
            let far = |eye: &Point| {
                let away = [0, 1, 2].map(|i| corner[i] - eye[i]);
                away.iter().map(|v| v * v).sum::<f32>()
            };
            let nearest = eyes.iter().map(far).fold(f32::MAX, f32::min).sqrt();
            ((SWAYS - nearest) / (0.3 * SWAYS)).clamp(0.0, 1.0)
        };
        let mut crowns = Self::default();
        for part in [&mut terrain.solid, &mut terrain.pierced] {
            let mut stays = Triangles::default();
            for (corners, surface) in part.corners.iter().zip(&part.surfaces) {
                let shares = corners.each_ref().map(share);
                let swings = surface.flags & LEAF != 0 && shares != [0.0; 3];
                let into = if swings {
                    &mut crowns.parts
                } else {
                    &mut stays
                };
                into.corners.push(*corners);
                into.surfaces.push(*surface);
                if swings {
                    crowns.shares.push(shares);
                }
            }
            *part = stays;
        }
        crowns
    }

    /// Corners at one place go the same way, so that nothing tears.
    fn swung(&self, wind: [f64; 2], second: f32) -> Triangles {
        let [wx, wz] = wind.map(|v| v as f32);
        let force = wx.hypot(wz);
        let reach = (force * CROWN_BEND).min(CROWN_FARTHEST);
        let quick = 0.9 + 0.1 * force;
        let swing = |corner: &Point, share: f32| {
            let [x, y, z] = *corner;
            let along = (x * wx + z * wz) / force;
            let gust = (second * quick - along * 0.3).sin();
            let shiver = (second * quick * 2.9 + x * 1.7 + y * 1.1).sin();
            let flutter = (second * quick * 4.3 + z * 1.9 + y * 1.4).sin();
            let far = reach * share;
            [
                x + far * (wx / force * (0.5 + gust) + 0.45 * shiver),
                y + far * 0.4 * flutter,
                z + far * (wz / force * (0.5 + gust) + 0.45 * flutter),
            ]
        };
        let corners = self.parts.corners.par_iter().zip(&self.shares);
        Triangles {
            corners: corners
                .map(|(corners, shares)| std::array::from_fn(|i| swing(&corners[i], shares[i])))
                .collect(),
            surfaces: self.parts.surfaces.clone(),
        }
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// A white picture whose texels are as dense as the digits say, 9 being whole.
fn drawn<const W: usize>(rows: &[&[u8; W]]) -> TexImage {
    let texels = rows.iter().flat_map(|row| row.iter());
    TexImage {
        w: W,
        h: rows.len(),
        pix: texels
            .map(|digit| Texel {
                r: 255,
                g: 255,
                b: 255,
                a: ((digit - b'0') as u16 * 255 / 9) as u8,
            })
            .collect(),
        has_transparent: true,
        has_translucent: true,
        mips: Default::default(),
    }
}

fn drop() -> TexImage {
    drawn(&[b"1", b"2", b"3", b"5", b"6", b"8", b"9", b"6"])
}

fn splash() -> TexImage {
    drawn(&[
        b"00000000",
        b"00050000",
        b"05000040",
        b"00000500",
        b"60040006",
        b"06000060",
        b"00799700",
        b"07999970",
    ])
}

fn flake() -> TexImage {
    drawn(&[b"0990", b"9999", b"9999", b"0990"])
}

fn leaf() -> TexImage {
    drawn(&[b"0099", b"0999", b"9990", b"9900"])
}

fn bolt() -> TexImage {
    drawn(&[b"9"])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(mesh: &mut Mesh, corners: [Point; 4], normal: Point) {
        let image = drawn(&[b"9"]);
        let finish = Finish {
            flags: LEAF,
            ..Finish::default()
        };
        mesh.polygon(&corners, &[[0.5; 2]; 4], normal, (0, &image), finish);
    }

    fn floor(mesh: &mut Mesh, y: f32, side: f32) {
        let corners = [[0., y, 0.], [side, y, 0.], [side, y, side], [0., y, side]];
        face(mesh, corners, [0., 1., 0.]);
    }

    fn air(weather: Weather, terrain: &mut Mesh) -> Air {
        let mut images = Textures::default();
        Air::over(
            weather,
            &[],
            8.0,
            &[[0.0; 3]],
            terrain,
            &mut [],
            &mut images,
        )
    }

    fn view() -> CameraBasisEcho {
        let camera = r#"{"x": 4, "y": 6, "z": 4, "yaw": 0, "pitch": 0}"#;
        let camera: crate::renderer::Camera = serde_json::from_str(camera).unwrap();
        camera.normalized().basis_echo().1
    }

    #[test]
    fn a_roof_keeps_the_ground_dry_and_the_rain_out() {
        let mut terrain = Mesh::default();
        floor(&mut terrain, 0.0, 1.0);
        let weather = Weather {
            rain: 1.0,
            ..Weather::default()
        };
        assert!(air(weather, &mut terrain.clone()).tops.at(0.5, 0.5) < 0.1);
        floor(&mut terrain, 5.0, 8.0);
        let air = air(weather, &mut terrain);
        let open: Vec<bool> = terrain
            .solid
            .surfaces
            .iter()
            .chain(&terrain.pierced.surfaces)
            .map(|s| s.flags & OPEN != 0)
            .collect();
        assert_eq!(open, [false, false, true, true]);
        let falling = air.moving(0.3, &view(), [0.0; 3]).pierced.corners;
        assert!(falling.len() > 1000);
        let under =
            |[x, y, z]: Point| (0.1..7.9).contains(&x) && (0.1..7.9).contains(&z) && y < 4.99;
        assert!(
            !falling
                .iter()
                .any(|corners| corners.map(under) == [true; 3])
        );
    }

    #[test]
    fn plants_bend_in_the_wind_but_stay_rooted() {
        let mut terrain = Mesh::default();
        let across = |mesh: &mut Mesh, y: f32| {
            let corners = [[0., y, 0.], [1., y, 1.], [1., y + 1., 1.], [0., y + 1., 0.]];
            face(mesh, corners, [1., 0., -1.]);
        };
        across(&mut terrain, 0.0);
        across(&mut terrain, 1.0);
        let weather = Weather {
            wind: [6.0, 0.0],
            ..Weather::default()
        };
        let before = terrain.pierced.corners.clone();
        let air = air(weather, &mut terrain);
        assert!(terrain.pierced.corners.is_empty());
        let after = air.plants.bent(weather.wind, 1.0).corners;
        let moved = before.iter().flatten().zip(after.iter().flatten());
        for (was, now) in moved {
            assert_eq!(was[0] == now[0], was[1] == 0.0, "{was:?} {now:?}");
        }
    }

    #[test]
    fn crowns_swing_without_tearing() {
        let mut terrain = Mesh::default();
        floor(&mut terrain, 3.0, 8.0);
        let weather = Weather {
            wind: [12.0, 4.0],
            ..Weather::default()
        };
        let air = air(weather, &mut terrain);
        assert!(terrain.solid.corners.is_empty() && terrain.pierced.corners.is_empty());
        let [first, second] = air.crowns.swung(weather.wind, 1.0).corners[..] else {
            panic!("a square is two triangles");
        };
        assert_eq!([first[0], first[2]], [second[0], second[1]]);
        assert_ne!(first[0], air.crowns.parts.corners[0][0]);
    }

    #[test]
    fn a_lightning_flickers_and_dies() {
        let strike = Strike {
            second: 1.0,
            at: [0.0; 3],
            power: 1.0,
        };
        assert_eq!(strike.power(0.99), 0.0);
        assert_eq!(strike.power(1.0), 1.0);
        assert!(strike.power(1.17) > strike.power(1.15));
        assert!(strike.power(2.0) < 0.01);
        let top = strike.pieces().into_iter().map(|(ends, _)| ends[1][1]);
        assert!(top.fold(0.0, f64::max) > 0.8 * BOLT_HIGH);
    }
}
