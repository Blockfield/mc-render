//! Smoke, fire, debris, flashes and flying things of a shot, given frame by frame.
use std::path::PathBuf;
use std::sync::Arc;

use serde::Deserialize;

use crate::assets::{TexImage, decode_png};
use crate::math::Affine3x4;
use crate::mesh::{Finish, Lamp, Mesh, PUFF, Point, Textures, ball};
use crate::packed;
use crate::person::Held;
use crate::renderer::CameraBasisEcho;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Effects {
    /// Pictures that sprites and chunks name by number.
    pub textures: Vec<PathBuf>,
    pub frames: Vec<EffectFrame>,
    /// What comes at some moment and lies there until the end.
    pub stays: Vec<Stay>,
}

/// What hangs in the air in one moment; places are in blocks of the world.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct EffectFrame {
    #[serde(deserialize_with = "packed::list_or_zero")]
    pub sprites: Vec<Sprite>,
    #[serde(deserialize_with = "packed::list_or_zero")]
    pub chunks: Vec<Chunk>,
    pub flashes: Vec<Flash>,
}

/// A flat picture that always faces the camera and takes light like a small cloud.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sprite {
    pub texture: usize,
    pub at: [f64; 3],
    /// Half of the width and of the height.
    pub size: [f64; 2],
    /// Radians around the line of sight.
    #[serde(default)]
    pub turn: f64,
    /// A sliver lies along this direction instead of facing the camera.
    #[serde(default)]
    pub along: Option<[f64; 3]>,
    pub color: [f32; 3],
    pub opacity: f32,
    /// How bright it shines by itself.
    #[serde(default)]
    pub glow: f32,
}

/// A box cut out of a block.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chunk {
    pub texture: usize,
    pub at: [f64; 3],
    pub size: [f64; 3],
    /// Axis and radians.
    #[serde(default)]
    pub turn: [f64; 4],
    /// Corner and side of the piece of the texture on every face, 0 to 1.
    pub piece: [f32; 3],
}

/// A box that lies still from the moment numbered `from`, such as a stain.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stay {
    pub from: usize,
    pub chunk: Chunk,
}

/// A light that burns for a moment.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flash {
    pub at: [f64; 3],
    pub color: [f32; 3],
}

/// A model that flies on its own, such as a rocket.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prop {
    pub model: Held,
    /// Place, then yaw, pitch and roll in degrees; nothing where it is not seen.
    pub frames: Vec<Option<[f64; 6]>>,
}

/// Faces of a unit box: the way out, then the two ways along the face.
const FACES: [[Point; 3]; 6] = [
    [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]],
    [[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]],
    [[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]],
    [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]],
    [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]],
    [[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]],
];
const CORNERS: [[f32; 2]; 4] = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];

impl Effects {
    pub(crate) fn load(&self) -> Result<Vec<Arc<TexImage>>, String> {
        let in_frames = self.frames.iter().flat_map(|frame| {
            let sprites = frame.sprites.iter().map(|s| s.texture);
            sprites.chain(frame.chunks.iter().map(|c| c.texture))
        });
        let mut used = in_frames.chain(self.stays.iter().map(|stay| stay.chunk.texture));
        if let Some(texture) = used.find(|t| *t >= self.textures.len()) {
            return Err(format!("effects have no texture {texture}"));
        }
        self.textures
            .iter()
            .map(|path| {
                let bytes =
                    std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
                decode_png(&bytes)
                    .map(Arc::new)
                    .ok_or_else(|| format!("invalid PNG texture: {}", path.display()))
            })
            .collect()
    }

    /// Everything that comes to lie still, in the order it comes.
    pub(crate) fn lying(
        &self,
        textures: &[Arc<TexImage>],
        origin: [f64; 3],
        images: &Textures,
    ) -> Lying {
        let mut stays: Vec<&Stay> = self.stays.iter().collect();
        stays.sort_by_key(|stay| stay.from);
        let mut lying = Lying::default();
        for stay in stays {
            let image = &textures[stay.chunk.texture];
            let image = (images.number(image), &**image);
            stay.chunk.add(origin, image, &mut lying.mesh);
            let Mesh { solid, pierced, .. } = &lying.mesh;
            let ends = [solid, pierced].map(|part| part.corners.len());
            lying.ends.push((stay.from, ends));
        }
        lying
    }
}

/// What comes to lie still during a clip: later things only add triangles to the end.
#[derive(Debug, Default)]
pub struct Lying {
    pub mesh: Mesh,
    /// The moment each thing comes at, and how many solid and pierced triangles there are with it.
    ends: Vec<(usize, [usize; 2])>,
}

impl Lying {
    /// How many solid and pierced triangles lie there at `moment`.
    pub fn by(&self, moment: usize) -> [usize; 2] {
        let count = self.ends.partition_point(|(from, _)| *from <= moment);
        count
            .checked_sub(1)
            .map_or([0; 2], |last| self.ends[last].1)
    }
}

impl EffectFrame {
    pub(crate) fn add(
        &self,
        textures: &[Arc<TexImage>],
        origin: [f64; 3],
        view: &CameraBasisEcho,
        into: &mut Mesh,
        images: &Textures,
    ) {
        for sprite in &self.sprites {
            let image = &textures[sprite.texture];
            sprite.add(origin, view, (images.number(image), image), into);
        }
        for chunk in &self.chunks {
            let image = &textures[chunk.texture];
            chunk.add(origin, (images.number(image), image), into);
        }
        into.lamps.extend(self.flashes.iter().map(|flash| Lamp {
            center: std::array::from_fn(|i| (flash.at[i] - origin[i]) as f32),
            color: flash.color,
        }));
    }
}

impl Sprite {
    fn add(
        &self,
        origin: [f64; 3],
        view: &CameraBasisEcho,
        image: (u32, &TexImage),
        into: &mut Mesh,
    ) {
        let toward: [f64; 3] = std::array::from_fn(|i| view.eye[i] - self.at[i]);
        let (across, up) = match self.along {
            Some(along) => (along, cross(along, toward)),
            None => {
                let (sin, cos) = self.turn.sin_cos();
                let mixed =
                    |a: f64, b: f64| std::array::from_fn(|i| view.right[i] * a + view.up[i] * b);
                (mixed(cos, sin), mixed(-sin, cos))
            }
        };
        let (across, up) = (unit(across), unit(up));
        let corners = CORNERS.map(|[u, v]| {
            std::array::from_fn(|i| {
                let side = across[i] * self.size[0] * f64::from(u);
                let height = up[i] * self.size[1] * f64::from(v);
                (self.at[i] - origin[i] + side + height) as f32
            })
        });
        let finish = Finish {
            flags: self.along.map_or_else(|| ball(self.turn), |_| PUFF),
            tint: self.color.map(|c| c.powf(2.2)),
            emission: self.glow,
            gloss: self.opacity,
        };
        let uvs = CORNERS.map(|[u, v]| [(u + 1.0) / 2.0, (1.0 - v) / 2.0]);
        let normal = cross(across, up).map(|v| v as f32);
        into.polygon(&corners, &uvs, normal, image, finish);
    }
}

impl Chunk {
    fn add(&self, origin: [f64; 3], image: (u32, &TexImage), into: &mut Mesh) {
        let [x, y, z] = std::array::from_fn(|i| self.at[i] - origin[i]);
        let [ax, ay, az, angle] = self.turn;
        let mut place = Affine3x4::translation(x, y, z);
        if angle != 0.0 {
            place = place.mul(&Affine3x4::from_axis_angle(ax, ay, az, angle));
        }
        let half = self.size.map(|s| s / 2.0);
        let [left, top, side] = self.piece;
        let uvs =
            CORNERS.map(|[u, v]| [left + side * (u + 1.0) / 2.0, top + side * (1.0 - v) / 2.0]);
        for [out, across, up] in FACES {
            let corners = CORNERS.map(|[u, v]| {
                let [a, b, c] = std::array::from_fn(|i| {
                    f64::from(out[i] + across[i] * u + up[i] * v) * half[i]
                });
                let (a, b, c) = place.apply_point(a, b, c);
                [a as f32, b as f32, c as f32]
            });
            let [a, b, c] = out.map(f64::from);
            let (a, b, c) = place.apply_dir(a, b, c);
            let normal = [a as f32, b as f32, c as f32];
            into.polygon(&corners, &uvs, normal, image, Finish::default());
        }
    }
}

impl Prop {
    /// Where the model stands in `frame`, counted from `origin`.
    pub(crate) fn place(&self, frame: usize, origin: [f64; 3]) -> Option<Affine3x4> {
        let [x, y, z, yaw, pitch, roll] = (*self.frames.get(frame)?)?;
        let turn = |axis: [f64; 3], degrees: f64| {
            Affine3x4::from_axis_angle(axis[0], axis[1], axis[2], degrees.to_radians())
        };
        let place = Affine3x4::translation(x - origin[0], y - origin[1], z - origin[2])
            .mul(&turn([0.0, 1.0, 0.0], 180.0 - yaw))
            .mul(&turn([1.0, 0.0, 0.0], -pitch))
            .mul(&turn([0.0, 0.0, 1.0], roll));
        Some(place)
    }
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let length = v.iter().map(|c| c * c).sum::<f64>().sqrt();
    v.map(|c| c / length.max(1e-12))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::Camera;

    fn white() -> TexImage {
        TexImage {
            w: 1,
            h: 1,
            pix: vec![crate::assets::Texel::default()],
            has_transparent: false,
            has_translucent: false,
            mips: Default::default(),
        }
    }

    #[test]
    fn a_sprite_faces_the_camera_and_keeps_its_size() {
        let camera: Camera =
            serde_json::from_str(r#"{"x": 0, "y": 0, "z": 0, "yaw": 0, "pitch": 0}"#).unwrap();
        let sprite: Sprite = serde_json::from_str(
            r#"{"texture": 0, "at": [0, 0, 5], "size": [1, 2], "color": [1, 1, 1], "opacity": 0.5}"#,
        )
        .unwrap();
        let mut mesh = Mesh::default();
        sprite.add([0.0; 3], &camera.basis_echo().1, (0, &white()), &mut mesh);
        let points: Vec<Point> = mesh.pierced.corners.iter().flatten().copied().collect();
        let widest = |i: usize| points.iter().map(|p| p[i]).fold(0.0, f32::max);
        assert!((widest(0) - 1.0).abs() < 1e-3 && (widest(1) - 2.0).abs() < 1e-3);
        assert!(points.iter().all(|p| (p[2] - 5.0).abs() < 1e-2));
    }

    #[test]
    fn a_chunk_is_a_closed_box_that_looks_outward() {
        let chunk: Chunk = serde_json::from_str(
            r#"{"texture": 0, "at": [3, 0, 0], "size": [2, 2, 2], "piece": [0, 0, 1]}"#,
        )
        .unwrap();
        let mut mesh = Mesh::default();
        chunk.add([3.0, 0.0, 0.0], (0, &white()), &mut mesh);
        assert_eq!(mesh.solid.corners.len(), 12);
        for (corners, surface) in mesh.solid.corners.iter().zip(&mesh.solid.surfaces) {
            for corner in corners {
                let out: f32 = (0..3).map(|i| corner[i] * surface.normal[i]).sum();
                assert!((out - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn what_stays_is_there_from_its_moment_on() {
        let effects: Effects = serde_json::from_str(
            r#"{"stays": [
                {"from": 4, "chunk": {"texture": 0, "at": [9, 0, 0], "size": [1, 1, 1], "piece": [0, 0, 1]}},
                {"from": 2, "chunk": {"texture": 0, "at": [0, 0, 0], "size": [1, 1, 1], "piece": [0, 0, 1]}}]}"#,
        )
        .unwrap();
        let image = Arc::new(white());
        let mut images = Textures::default();
        images.id(&image);
        let lying = effects.lying(&[image], [0.0; 3], &images);
        assert_eq!([1, 2, 3, 4, 9].map(|m| lying.by(m)[0]), [0, 12, 12, 24, 24]);
        assert!(
            lying.mesh.solid.corners[..12]
                .iter()
                .flatten()
                .all(|p| p[0] < 1.0)
        );
    }
}
