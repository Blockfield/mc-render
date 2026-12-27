//! Rain, snow, wet and white ground, and plants in the wind.
use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;

use crate::assets::{TexImage, Texel};
use crate::mesh::{Finish, Mesh, OPEN, PUFF, Point, Textures, Triangles, WATER};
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
    /// Blocks a second towards x and z.
    pub wind: [f64; 2],
}

/// A kind of thing that falls: how many there are around the eye at most, how far to the sides and
/// up and down, and how fast they fall.
struct Fall {
    count: usize,
    reach: [f64; 2],
    speed: f64,
}

const RAIN: Fall = Fall {
    count: 14000,
    reach: [22.0, 13.0],
    speed: 22.0,
};
const SNOW: Fall = Fall {
    count: 9000,
    reach: [18.0, 10.0],
    speed: 1.7,
};
/// Nothing falls so close to the eye that it would cover the picture.
const NEAREST: f64 = 1.3;
/// Half of the length and width of a drop on its way, and how dense it is.
const DROP: [f64; 2] = [0.42, 0.008];
const DROP_DENSE: f32 = 0.55;
/// Seconds that a splash lasts, and half of its size at the end.
const SPLASH: f64 = 0.14;
const SPLASH_SIZE: f64 = 0.06;
const FLAKE_SIZE: f64 = 0.022;
/// How far from the camera plants move, in blocks.
const SWAYS: f32 = 40.0;
/// How far the top of a block high plant goes in a wind of one block a second, and at most.
const BEND: f32 = 0.012;
const FARTHEST: f32 = 0.16;

/// What a shot has of the weather besides the light.
#[derive(Default)]
pub(crate) struct Air {
    weather: Weather,
    tops: Tops,
    plants: Plants,
    pictures: Option<[(u32, Arc<TexImage>); 3]>,
}

impl Air {
    /// Marks what lies under the open sky and takes plants near `eyes` out of the terrain.
    pub fn over(
        weather: Weather,
        radius: f64,
        eyes: &[Point],
        terrain: &mut Mesh,
        standing: &mut [(usize, Mesh)],
        images: &mut Textures,
    ) -> Self {
        if weather == Weather::default() {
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
            pictures: Some([drop(), splash(), flake()].map(|image| {
                let image = Arc::new(image);
                (images.id(&image), image)
            })),
            weather,
            tops,
        }
    }

    /// Everything the weather moves, `second` seconds into the clip.
    pub fn moving(&self, second: f64, view: &CameraBasisEcho, origin: [f64; 3]) -> Mesh {
        let mut mesh = Mesh {
            pierced: self.plants.bent(self.weather.wind, second as f32),
            ..Mesh::default()
        };
        let Some([drop, splash, flake]) = &self.pictures else {
            return mesh;
        };
        let wind = self.weather.wind;
        let eye: [f64; 3] = std::array::from_fn(|i| view.eye[i] - origin[i]);
        let put = |mesh: &mut Mesh, at: [f64; 3], sides: [[f64; 3]; 2], dense, picture| {
            let (id, image): &(u32, Arc<TexImage>) = picture;
            let [across, up] = sides;
            let corners = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]].map(|[u, v]: [f64; 2]| {
                std::array::from_fn(|i| (at[i] + across[i] * u + up[i] * v) as f32)
            });
            let finish = Finish {
                flags: PUFF,
                tint: [0.86, 0.91, 1.0],
                gloss: dense,
                ..Finish::default()
            };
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
                put(&mut mesh, at, sides, DROP_DENSE, drop);
            } else if since < SPLASH {
                let part = since / SPLASH;
                let size = SPLASH_SIZE * (0.35 + 0.65 * part);
                let at = [at[0], top + size, at[2]];
                let sides = [scaled(view.right, size), [0.0, size, 0.0]];
                put(&mut mesh, at, sides, 0.6 * (1.0 - part as f32), splash);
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
                put(&mut mesh, at, sides, 0.95, flake);
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::LEAF;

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
        Air::over(weather, 8.0, &[[0.0; 3]], terrain, &mut [], &mut images)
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
}
