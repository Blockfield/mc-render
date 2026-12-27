//! Triangles of a whole scene, terrain and people together, for renderers that trace light.
use crate::assets::{TexImage, Texel};
use rustc_hash::FxHashMap;
use std::sync::Arc;

pub type Point = [f32; 3];

/// Shines by itself; `emission` says how bright.
pub const GLOWS: u32 = 1;
/// Texels let light through by their alpha instead of cutting a hole.
pub const GLASS: u32 = 2;
pub const WATER: u32 = 4;
/// Light that falls on one side of a leaf also shows on the other.
pub const LEAF: u32 = 8;
/// A small cloud: light scatters in it both ways, and `gloss` says how dense it is.
pub const PUFF: u32 = 16;
/// A puff that faces the camera and is shaded as a ball; its turn is in the upper half of the flags.
pub const BALL: u32 = 32;
/// Looks up at the open sky, so that rain and snow reach it.
pub const OPEN: u32 = 64;
const TURN_SHIFT: u32 = 16;
/// Where the polish of a face lies in its flags.
const POLISH_SHIFT: u32 = 8;
const POLISHES: f32 = 127.0;
/// The polish from which on a face is of metal.
pub(crate) const METAL: f32 = 0.8;
/// Set where the texture of a face is a mirror picture.
const MIRRORED: u32 = 1 << 31;
/// Turns of a texture that are told apart.
const TURNS: f32 = 32768.0;

/// Flags of a face as smooth as `polish` says: 0 for wool or earth, 1 for a mirror. It matters only to
/// the shine of [`crate::shot::Shaders`].
pub(crate) fn polished(polish: f32) -> u32 {
    ((polish.clamp(0.0, 1.0) * POLISHES) as u32) << POLISH_SHIFT
}

/// How smooth a block is, by its name.
pub(crate) fn polish_of(block: &str) -> f32 {
    let name = block.split_once(':').map_or(block, |(_, name)| name);
    let any = |words: &[&str]| words.iter().any(|word| name.contains(word));
    if any(&[
        "wool", "carpet", "dirt", "grass", "gravel", "powder", "hay", "sandbag", "mud", "moss",
        "leaves",
    ]) {
        0.0
    } else if any(&[
        "iron",
        "netherite",
        "anvil",
        "chain",
        "rail",
        "copper",
        "gold",
        "hopper",
        "cauldron",
        "steel",
    ]) {
        METAL
    } else if any(&["ice", "glazed", "obsidian"]) {
        0.7
    } else if any(&["polished", "smooth", "quartz", "tile"]) {
        0.6
    } else if any(&["concrete", "coal_block", "terracotta"]) {
        0.4
    } else if any(&[
        "planks",
        "door",
        "log",
        "wood",
        "chest",
        "barrel",
        "bookshelf",
    ]) {
        0.3
    } else {
        0.2
    }
}

/// Flags of a ball turned by `radians` around the line of sight.
pub fn ball(radians: f64) -> u32 {
    let part = (radians / std::f64::consts::TAU).rem_euclid(1.0);
    PUFF | BALL | (((part * 65536.0) as u32 & 0xffff) << TURN_SHIFT)
}

pub(crate) fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Which way the texture of a face runs, for the upper half of its flags: the turn of its rows from
/// the first axis that the shader makes of the normal, and whether it is mirrored.
fn grain(corners: &[Point; 3], uvs: &[[f32; 2]; 3], n: Point) -> u32 {
    let [a, b]: [Point; 2] = [1, 2].map(|i| std::array::from_fn(|k| corners[i][k] - corners[0][k]));
    let [da, db] = [1, 2].map(|i| [0, 1].map(|k| uvs[i][k] - uvs[0][k]));
    let area = da[0] * db[1] - da[1] * db[0];
    let along = |axis: usize| -> Point {
        std::array::from_fn(|k| (a[k] * db[axis] - b[k] * da[axis]) * area.signum())
    };
    let (rows, columns) = (along(1), along(0).map(|v| -v));
    let sign = if n[2] >= 0.0 { 1.0 } else { -1.0 };
    let part = -1.0 / (sign + n[2]);
    let across = [
        1.0 + sign * n[0] * n[0] * part,
        sign * n[0] * n[1] * part,
        -sign * n[0],
    ];
    let turn = dot(rows, cross(n, across)).atan2(dot(rows, across)) / std::f32::consts::TAU;
    let mirrored = if dot(cross(n, rows), columns) < 0.0 {
        MIRRORED
    } else {
        0
    };
    mirrored | (((turn.rem_euclid(1.0) * TURNS) as u32 % TURNS as u32) << TURN_SHIFT)
}

/// Holes and overlays lie this far in front of the face they share a plane with.
const OVERLAY_LIFT: f32 = 0.000_6;

/// How a face takes light, apart from its texture.
#[derive(Debug, Clone, Copy)]
pub struct Finish {
    pub flags: u32,
    pub tint: [f32; 3],
    pub emission: f32,
    /// 0 for a dull surface, 1 for polished metal.
    pub gloss: f32,
}

impl Default for Finish {
    fn default() -> Self {
        Self {
            flags: 0,
            tint: [1.0; 3],
            emission: 0.0,
            gloss: 0.0,
        }
    }
}

/// Everything a hit needs to know about its triangle, as the shader reads it.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Surface {
    pub uv: [[f32; 2]; 3],
    pub normal: Point,
    pub texture: u32,
    pub tint: [f32; 3],
    pub flags: u32,
    pub emission: f32,
    pub gloss: f32,
}

#[derive(Debug, Default, Clone)]
pub struct Triangles {
    pub corners: Vec<[Point; 3]>,
    pub surfaces: Vec<Surface>,
}

/// A block that lights its surroundings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lamp {
    pub center: Point,
    pub color: [f32; 3],
}

/// Triangles without holes, and those a ray must look at texel by texel.
#[derive(Debug, Default, Clone)]
pub struct Mesh {
    pub solid: Triangles,
    pub pierced: Triangles,
    /// Puffs that shine too brightly to cast a shadow; a ray to a light need not look at them.
    pub shining: Triangles,
    pub lamps: Vec<Lamp>,
}

impl Triangles {
    pub(crate) fn extend(&mut self, other: &Self) {
        self.corners.extend_from_slice(&other.corners);
        self.surfaces.extend_from_slice(&other.surfaces);
    }
}

impl Mesh {
    fn parts(&self) -> [&Triangles; 3] {
        [&self.solid, &self.pierced, &self.shining]
    }

    fn parts_mut(&mut self) -> [&mut Triangles; 3] {
        [&mut self.solid, &mut self.pierced, &mut self.shining]
    }

    pub(crate) fn extend(&mut self, other: &Self) {
        self.solid.extend(&other.solid);
        self.pierced.extend(&other.pierced);
        self.shining.extend(&other.shining);
        self.lamps.extend_from_slice(&other.lamps);
    }

    /// Makes place for the triangles of other meshes.
    pub(crate) fn reserve<'a>(&mut self, others: impl Iterator<Item = &'a Self>) {
        let mut counts = [0; 3];
        for other in others {
            for (count, part) in counts.iter_mut().zip(other.parts()) {
                *count += part.corners.len();
            }
        }
        for (part, more) in self.parts_mut().into_iter().zip(counts) {
            part.corners.reserve(more);
            part.surfaces.reserve(more);
        }
    }

    /// Adds another mesh moved by `shift`.
    pub(crate) fn extend_moved(&mut self, other: &Self, shift: Point) {
        let moved = |point: Point| std::array::from_fn(|i| point[i] + shift[i]);
        for (part, more) in self.parts_mut().into_iter().zip(other.parts()) {
            let corners = more.corners.iter().map(|corners| corners.map(moved));
            part.corners.extend(corners);
            part.surfaces.extend_from_slice(&more.surfaces);
        }
        self.lamps.extend(other.lamps.iter().map(|lamp| Lamp {
            center: moved(lamp.center),
            ..*lamp
        }));
    }

    /// Tells every face which way its texture runs, which only the relief of [`crate::shot::Shaders`] needs.
    pub(crate) fn grained(&mut self) {
        for part in [&mut self.solid, &mut self.pierced] {
            for (corners, surface) in part.corners.iter().zip(&mut part.surfaces) {
                if surface.flags & PUFF == 0 {
                    surface.flags |= grain(corners, &surface.uv, surface.normal);
                }
            }
        }
    }

    /// Gives every texture the number that `ids` lists for its old one.
    pub(crate) fn renumber(&mut self, ids: &[u32]) {
        for part in self.parts_mut() {
            for surface in &mut part.surfaces {
                surface.texture = ids[surface.texture as usize];
            }
        }
    }

    /// Adds a convex polygon whose corners turn around `normal`.
    pub fn polygon(
        &mut self,
        corners: &[Point],
        uvs: &[[f32; 2]],
        normal: Point,
        texture: (u32, &TexImage),
        finish: Finish,
    ) {
        let length = normal.iter().map(|v| v * v).sum::<f32>().sqrt();
        if length < 1e-12 {
            return;
        }
        let normal = normal.map(|v| v / length);
        let (texture, image) = texture;
        let partly = finish.flags & (GLASS | WATER | PUFF) != 0;
        let lift = if image.has_transparent || partly {
            OVERLAY_LIFT
        } else {
            0.0
        };
        let into = if finish.flags & PUFF != 0 && finish.emission >= 1.0 {
            &mut self.shining
        } else if partly {
            &mut self.pierced
        } else {
            match Holes::of(image, uvs) {
                Holes::None => &mut self.solid,
                Holes::Some => &mut self.pierced,
                Holes::Everywhere => return,
            }
        };
        let lifted = |i: usize| std::array::from_fn(|k| corners[i][k] + normal[k] * lift);
        for last in 2..corners.len() {
            let turn = [0, last - 1, last];
            into.corners.push(turn.map(lifted));
            into.surfaces.push(Surface {
                uv: turn.map(|i| uvs[i]),
                normal,
                texture,
                tint: finish.tint,
                flags: finish.flags,
                emission: finish.emission,
                gloss: finish.gloss,
            });
        }
    }
}

/// Texels of a face that cut holes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Holes {
    None,
    Some,
    Everywhere,
}

/// How far, in texels, a face may reach over the edge of one it does not show.
const OVER_EDGE: f32 = 0.001;
/// Alpha of the faintest texel that stops a ray.
const STOPS: u8 = 128;

impl Holes {
    /// Looks at the texels around the corners of a face.
    fn of(image: &TexImage, uvs: &[[f32; 2]]) -> Self {
        if !image.has_transparent {
            return Self::None;
        }
        let [columns, rows] = [(0, image.w), (1, image.h)].map(|(axis, side)| {
            let ends = uvs.iter().map(|uv| uv[axis] * side as f32);
            let low = ends.clone().fold(f32::MAX, f32::min) + OVER_EDGE;
            let high = ends.fold(f32::MIN, f32::max) - OVER_EDGE;
            let last = side - 1;
            (low.max(0.0) as usize).min(last)..=(high.max(low).max(0.0) as usize).min(last)
        });
        let mut stops = rows.flat_map(|y| {
            let row = y * image.w;
            image.pix[row + columns.start()..=row + columns.end()]
                .iter()
                .map(|texel| texel.a >= STOPS)
        });
        let first = stops.next();
        match first {
            Some(first) if stops.any(|next| next != first) => Self::Some,
            Some(false) => Self::Everywhere,
            _ => Self::None,
        }
    }
}

/// Textures by identity, in the order the triangles number them.
#[derive(Debug, Default, Clone)]
pub struct Textures {
    pub list: Vec<Arc<TexImage>>,
    known: FxHashMap<usize, u32>,
}

impl Textures {
    pub fn id(&mut self, image: &Arc<TexImage>) -> u32 {
        *self
            .known
            .entry(Arc::as_ptr(image) as usize)
            .or_insert_with(|| {
                self.list.push(image.clone());
                (self.list.len() - 1) as u32
            })
    }

    /// The number of an image that [`Self::id`] has already seen.
    pub fn number(&self, image: &Arc<TexImage>) -> u32 {
        self.known[&(Arc::as_ptr(image) as usize)]
    }
}

/// The colour a glowing block throws around: the mean of its brighter texels.
pub(crate) fn glow_color(image: &TexImage) -> [f32; 3] {
    let bright = |t: &Texel| u32::from(t.r) + u32::from(t.g) + u32::from(t.b);
    let seen = || image.pix.iter().filter(|t| t.a > 127);
    let top = seen().map(bright).max().unwrap_or(0);
    let mut sum = [0.0f32; 3];
    let mut count = 0.0f32;
    for texel in seen().filter(|t| bright(t) * 3 >= top * 2) {
        for (total, value) in sum.iter_mut().zip([texel.r, texel.g, texel.b]) {
            *total += (f32::from(value) / 255.0).powf(2.2);
        }
        count += 1.0;
    }
    sum.map(|v| v / count.max(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(alpha: u8) -> TexImage {
        TexImage {
            w: 1,
            h: 1,
            pix: vec![Texel {
                r: 255,
                g: 128,
                b: 0,
                a: alpha,
            }],
            has_transparent: alpha == 0,
            has_translucent: false,
            mips: Default::default(),
        }
    }

    const SQUARE: [Point; 4] = [[0., 0., 0.], [1., 0., 0.], [1., 0., 1.], [0., 0., 1.]];

    #[test]
    fn a_quad_with_holes_is_lifted_off_the_face_below() {
        let mut mesh = Mesh::default();
        let uvs = [[0.0; 2]; 4];
        let mut torn = image(255);
        (torn.w, torn.has_transparent) = (2, true);
        torn.pix.push(Texel::default());
        let across = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let up = [0.0, 2.0, 0.0];
        mesh.polygon(&SQUARE, &uvs, up, (0, &image(255)), Finish::default());
        mesh.polygon(&SQUARE, &across, up, (1, &torn), Finish::default());
        assert_eq!(mesh.solid.corners.len(), 2);
        assert_eq!(mesh.pierced.corners.len(), 2);
        assert_eq!(mesh.solid.surfaces[0].normal, [0.0, 1.0, 0.0]);
        assert_eq!(mesh.solid.corners[0][0][1], 0.0);
        assert_eq!(mesh.pierced.corners[0][0][1], OVERLAY_LIFT);
    }

    #[test]
    fn only_faces_with_holes_in_them_are_pierced() {
        let mut skin = image(255);
        (skin.w, skin.has_transparent) = (3, true);
        skin.pix.push(Texel::default());
        skin.pix.push(Texel::default());
        let face = |from: f32, to: f32| {
            let ends = [[from, 0.0], [to, 0.0], [to, 1.0], [from, 1.0]];
            let uvs = ends.map(|[u, v]| [u / 3.0, v]);
            let mut mesh = Mesh::default();
            let up = [0.0, 1.0, 0.0];
            mesh.polygon(&SQUARE, &uvs, up, (0, &skin), Finish::default());
            [mesh.solid, mesh.pierced].map(|part| part.corners.len())
        };
        assert_eq!(face(0.0, 1.0), [2, 0]);
        assert_eq!(face(0.0, 2.0), [0, 2]);
        assert_eq!(face(1.0, 3.0), [0, 0]);
    }

    #[test]
    fn a_face_knows_which_way_its_texture_runs() {
        let flags = |uvs: [[f32; 2]; 4]| {
            let mut mesh = Mesh::default();
            let up = [0.0, 1.0, 0.0];
            mesh.polygon(&SQUARE, &uvs, up, (0, &image(255)), Finish::default());
            mesh.grained();
            mesh.solid
                .surfaces
                .iter()
                .map(|s| s.flags)
                .collect::<Vec<_>>()
        };
        let straight = flags([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]);
        let turned = flags([[0., 1.], [0., 0.], [1., 0.], [1., 1.]]);
        let mirrored = flags([[1., 0.], [0., 0.], [0., 1.], [1., 1.]]);
        assert!([&straight, &turned, &mirrored].iter().all(|f| f[0] == f[1]));
        let turn = |flags: &[u32]| (flags[0] & !MIRRORED) >> TURN_SHIFT;
        let quarter = (turn(&turned) + TURNS as u32 - turn(&straight)) % TURNS as u32;
        assert!(
            [8192, 24576].iter().any(|q| quarter.abs_diff(*q) <= 1),
            "{quarter}"
        );
        assert_ne!(straight[0] & MIRRORED, mirrored[0] & MIRRORED);
    }

    #[test]
    fn iron_is_metal_and_earth_is_dull() {
        let polish = ["minecraft:iron_block", "minecraft:coarse_dirt", "stone"].map(polish_of);
        assert_eq!(polish, [METAL, 0.0, 0.2]);
        assert!(polished(1.0) < 1 << TURN_SHIFT && polished(0.0) == 0);
    }

    #[test]
    fn puffs_brighter_than_light_cast_no_shadow() {
        let mut mesh = Mesh::default();
        for emission in [0.9, 1.0] {
            let finish = Finish {
                flags: PUFF,
                emission,
                ..Finish::default()
            };
            let up = [0.0, 1.0, 0.0];
            mesh.polygon(&SQUARE, &[[0.0; 2]; 4], up, (0, &image(255)), finish);
        }
        assert_eq!(mesh.pierced.corners.len(), 2);
        assert_eq!(mesh.shining.corners.len(), 2);
    }

    #[test]
    fn dark_texels_do_not_dim_the_glow() {
        let mut lantern = image(255);
        lantern.pix.push(Texel {
            a: 255,
            ..Texel::default()
        });
        assert_eq!(glow_color(&lantern), glow_color(&image(255)));
    }
}
