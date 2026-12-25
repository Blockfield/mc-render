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
const TURN_SHIFT: u32 = 16;

/// Flags of a ball turned by `radians` around the line of sight.
pub fn ball(radians: f64) -> u32 {
    let part = (radians / std::f64::consts::TAU).rem_euclid(1.0);
    PUFF | BALL | (((part * 65536.0) as u32 & 0xffff) << TURN_SHIFT)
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

/// Triangles whose texture has no holes, and those a ray must look at texel by texel.
#[derive(Debug, Default, Clone)]
pub struct Mesh {
    pub solid: Triangles,
    pub pierced: Triangles,
    pub lamps: Vec<Lamp>,
}

impl Triangles {
    fn extend(&mut self, other: &Self) {
        self.corners.extend_from_slice(&other.corners);
        self.surfaces.extend_from_slice(&other.surfaces);
    }
}

impl Mesh {
    pub(crate) fn extend(&mut self, other: &Self) {
        self.solid.extend(&other.solid);
        self.pierced.extend(&other.pierced);
        self.lamps.extend_from_slice(&other.lamps);
    }

    /// Makes place for the triangles of other meshes.
    pub(crate) fn reserve<'a>(&mut self, others: impl Iterator<Item = &'a Self>) {
        let [mut solid, mut pierced] = [0; 2];
        for other in others {
            solid += other.solid.corners.len();
            pierced += other.pierced.corners.len();
        }
        for (part, more) in [(&mut self.solid, solid), (&mut self.pierced, pierced)] {
            part.corners.reserve(more);
            part.surfaces.reserve(more);
        }
    }

    /// Adds another mesh moved by `shift`.
    pub(crate) fn extend_moved(&mut self, other: &Self, shift: Point) {
        let moved = |point: Point| std::array::from_fn(|i| point[i] + shift[i]);
        for (part, more) in [
            (&mut self.solid, &other.solid),
            (&mut self.pierced, &other.pierced),
        ] {
            let corners = more.corners.iter().map(|corners| corners.map(moved));
            part.corners.extend(corners);
            part.surfaces.extend_from_slice(&more.surfaces);
        }
        self.lamps.extend(other.lamps.iter().map(|lamp| Lamp {
            center: moved(lamp.center),
            ..*lamp
        }));
    }

    /// Gives every texture the number that `ids` lists for its old one.
    pub(crate) fn renumber(&mut self, ids: &[u32]) {
        for part in [&mut self.solid, &mut self.pierced] {
            for surface in &mut part.surfaces {
                surface.texture = ids[surface.texture as usize];
            }
        }
    }

    /// Adds a polygon of three or four corners that turn around `normal`.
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
        let pierced = image.has_transparent || finish.flags & (GLASS | WATER | PUFF) != 0;
        let (into, lift) = if pierced {
            (&mut self.pierced, OVERLAY_LIFT)
        } else {
            (&mut self.solid, 0.0)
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
        let up = [0.0, 2.0, 0.0];
        mesh.polygon(&SQUARE, &uvs, up, (0, &image(255)), Finish::default());
        mesh.polygon(&SQUARE, &uvs, up, (1, &image(0)), Finish::default());
        assert_eq!(mesh.solid.corners.len(), 2);
        assert_eq!(mesh.pierced.corners.len(), 2);
        assert_eq!(mesh.solid.surfaces[0].normal, [0.0, 1.0, 0.0]);
        assert_eq!(mesh.solid.corners[0][0][1], 0.0);
        assert_eq!(mesh.pierced.corners[0][0][1], OVERLAY_LIFT);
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
