//! Software raster for worker shots. Terrain is meshed per 16x16x16 section,
//! only for sections inside the view, and the meshes stay cached across shots
//! and across reloads of the same map while the section's 3x3 chunk
//! neighbourhood keeps its stored bytes. Faces are lit on their first painted
//! texel, so faces hidden behind others never pay for lighting.
use super::*;
use crate::assets::{BakedModel, TexImage, TintKind};
use crate::world::FluidDef;
use rustc_hash::FxHashMap;
use std::cell::Cell;
use std::sync::{Arc, Weak};

type Point = [f32; 3];

const SHADE: u8 = 1;
const EMISSIVE: u8 = 2;
const TRANSLUCENT: u8 = 4;
/// Smooth light and AO at the face centre, as for full opaque cubes.
const AO: u8 = 8;
/// Three corners: `o`, `o + e1`, `o + e1 + e2`.
const TRI: u8 = 16;
/// The outward normal is `e2 x e1` instead of `e1 x e2`.
const FLIP: u8 = 32;
/// Display faces keep the colour computed when the frame built them.
const ENTITY: u8 = 64;
/// Corner colour byte that marks a face not lit yet.
const UNLIT: u8 = u8::MAX;
const UNLIT_CORNERS: Corners = [[UNLIT; 3]; 4];
/// Light per corner, 0..2 in steps of 1/127, so a face stays 96 bytes.
type Corners = [[u8; 3]; 4];

fn pack_light(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| (v * 127.).round().clamp(0., 254.) as u8)
}

fn unpack_light(c: [u8; 3]) -> [f32; 3] {
    c.map(|v| f32::from(v) / 127.)
}

/// One quad (a parallelogram `o`, `o + e1`, `o + e1 + e2`, `o + e2`) or
/// triangle with affine texture coordinates.
#[derive(Clone)]
struct Face {
    o: Point,
    e1: Point,
    e2: Point,
    uv: [f32; 2],
    du: [f32; 2],
    dv: [f32; 2],
    /// Light at corners 0..3 (see `corner`), interpolated across the face
    /// like the client's smooth lighting; `UNLIT` until first painted.
    color: Cell<Corners>,
    block: [i32; 3],
    tex: u32,
    /// Static tint (255 = none), applied unless `tint_kind` is dynamic.
    tint: [u8; 3],
    /// Dominant axis of the normal: face shade and AO side.
    axis: [i8; 3],
    tint_kind: TintKind,
    flags: u8,
}

impl Face {
    fn corners(&self) -> usize {
        if self.flags & TRI != 0 { 3 } else { 4 }
    }

    fn corner(&self, i: usize) -> (Point, [f32; 2]) {
        let a = if i == 1 || i == 2 { 1. } else { 0. };
        let b = if i >= 2 { 1. } else { 0. };
        (
            std::array::from_fn(|k| self.o[k] + a * self.e1[k] + b * self.e2[k]),
            std::array::from_fn(|k| self.uv[k] + a * self.du[k] + b * self.dv[k]),
        )
    }

    fn normal(&self) -> Point {
        let (a, b) = (self.e1, self.e2);
        let n = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        if self.flags & FLIP != 0 {
            n.map(|v| -v)
        } else {
            n
        }
    }

    /// Centroid: `o + (e1 + e2) / 2` for a quad, `o + 2/3 e1 + 1/3 e2` for a triangle.
    fn center(&self) -> Point {
        let (a, b) = if self.flags & TRI != 0 {
            (2. / 3., 1. / 3.)
        } else {
            (0.5, 0.5)
        };
        std::array::from_fn(|i| self.o[i] + a * self.e1[i] + b * self.e2[i])
    }
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn tint_bytes(t: [f32; 3]) -> [u8; 3] {
    t.map(|v| (v.clamp(0., 1.) * 255.).round() as u8)
}

/// Textures by identity, so faces carry a 4-byte index instead of an `Arc`.
#[derive(Default)]
struct Textures {
    list: Vec<Arc<TexImage>>,
    index: FxHashMap<usize, u32>,
    plain: FxHashMap<[u8; 4], u32>,
}

impl Textures {
    fn id(&mut self, tex: &Arc<TexImage>) -> u32 {
        *self
            .index
            .entry(Arc::as_ptr(tex) as usize)
            .or_insert_with(|| {
                self.list.push(tex.clone());
                (self.list.len() - 1) as u32
            })
    }

    /// One-texel texture for blocks drawn as fallback cubes.
    fn plain(&mut self, c: Texel) -> u32 {
        let key = [c.r, c.g, c.b, c.a];
        if let Some(&id) = self.plain.get(&key) {
            return id;
        }
        let tex = Arc::new(TexImage {
            w: 1,
            h: 1,
            pix: vec![c],
            has_transparent: c.a < 255,
            has_translucent: c.a > 0 && c.a < 255,
            mips: Default::default(),
        });
        let id = self.id(&tex);
        self.plain.insert(key, id);
        id
    }
}

struct SectionMesh {
    stamp: u64,
    faces: Vec<Face>,
    min: Point,
    max: Point,
    used: u64,
}

impl SectionMesh {
    fn bytes(&self) -> usize {
        self.faces.capacity() * std::mem::size_of::<Face>() + 96
    }
}

/// Cached section meshes; see the module docs.
pub(crate) struct Cache {
    scene: Weak<WorldScene>,
    lighting: Option<(Environment, bool)>,
    textures: Textures,
    sections: FxHashMap<(i32, i32, i32), SectionMesh>,
    bytes: usize,
    budget: usize,
    clock: u64,
    /// After this instant a frame draws cached sections only and leaves the
    /// rest for later frames.
    pub(crate) deadline: Option<std::time::Instant>,
    /// What the last frame did, for the worker's timings.
    pub(crate) stats: Stats,
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Stats {
    pub mesh_ms: u64,
    pub draw_ms: u64,
    pub sections_built: usize,
    pub sections_cached: usize,
    /// Sections drawn and dropped: the mesh cache was full.
    pub sections_streamed: usize,
    /// Visible sections not meshed: the frame's deadline passed.
    #[serde(skip_serializing_if = "is_zero")]
    pub sections_deferred: usize,
    pub faces: usize,
    pub mesh_mib: usize,
}

const DEFAULT_MESH_BYTES: usize = 72 << 20;
/// Textures (baked display text and block faces) kept between shots; older
/// caches are dropped whole with their section meshes once this grows past.
const TEXTURE_BUDGET_BYTES: usize = 12 << 20;

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl Default for Cache {
    fn default() -> Self {
        let budget = std::env::var("MC_RENDER_MESH_BYTES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEFAULT_MESH_BYTES);
        Self {
            scene: Weak::new(),
            lighting: None,
            textures: Textures::default(),
            sections: FxHashMap::default(),
            bytes: 0,
            budget,
            clock: 0,
            deadline: None,
            stats: Stats::default(),
        }
    }
}

/// Display faces per frame: a runaway entity count falls back to rays.
const MAX_ENTITY_FACES: usize = 2_000_000;
/// Margin around a section for geometry protruding from its blocks.
const PROTRUDE: f32 = 2.;

struct Builder<'a> {
    world: &'a WorldScene,
    lut: &'a [[Rgb; 16]; 16],
    textures: &'a mut Textures,
    faces: Vec<Face>,
}

/// Cells of a section plus a one-cell border taken from the six face
/// neighbours, so culling reads plain arrays.
const PAD: usize = 18;

fn padded_ids(world: &WorldScene, cx: i32, sy: i32, cz: i32) -> Box<[u16; PAD * PAD * PAD]> {
    let mut grid = Box::new([0u16; PAD * PAD * PAD]);
    let at = |x: i32, y: i32, z: i32| {
        ((y + 1) as usize * PAD + (z + 1) as usize) * PAD + (x + 1) as usize
    };
    let section = |cx: i32, sy: i32, cz: i32| {
        world
            .chunks
            .get(&(cx, cz))
            .and_then(|ch| ch.sections.get(&sy))
    };
    if let Some(sec) = section(cx, sy, cz) {
        for y in 0..16 {
            for z in 0..16 {
                for x in 0..16 {
                    grid[at(x, y, z)] = sec.block_at(x as usize, y as usize, z as usize);
                }
            }
        }
    }
    // Neighbour layers: (offset of the neighbour section, its cell, our cell).
    type Cell3 = fn(i32, i32) -> (i32, i32, i32);
    let faces: [((i32, i32, i32), Cell3, Cell3); 6] = [
        ((0, -1, 0), |a, b| (a, 15, b), |a, b| (a, -1, b)),
        ((0, 1, 0), |a, b| (a, 0, b), |a, b| (a, 16, b)),
        ((0, 0, -1), |a, b| (a, b, 15), |a, b| (a, b, -1)),
        ((0, 0, 1), |a, b| (a, b, 0), |a, b| (a, b, 16)),
        ((-1, 0, 0), |a, b| (15, a, b), |a, b| (-1, a, b)),
        ((1, 0, 0), |a, b| (0, a, b), |a, b| (16, a, b)),
    ];
    for ((dx, dy, dz), theirs, ours) in faces {
        let Some(sec) = section(cx + dx, sy + dy, cz + dz) else {
            continue;
        };
        for a in 0..16 {
            for b in 0..16 {
                let (x, y, z) = theirs(a, b);
                let (px, py, pz) = ours(a, b);
                grid[at(px, py, pz)] = sec.block_at(x as usize, y as usize, z as usize);
            }
        }
    }
    grid
}

impl Builder<'_> {
    /// Faces of one section, in the shared frame of block coordinates.
    fn section(&mut self, cx: i32, sy: i32, cz: i32) {
        let w = self.world;
        let Some(chunk) = w.chunks.get(&(cx, cz)) else {
            return;
        };
        let Some(sec) = chunk.sections.get(&sy) else {
            return;
        };
        if sec.blocks.is_none() && sec.uniform == 0 {
            return;
        }
        // Replaced cells read as non-opaque through the world lookups.
        let exact = (-1..=1).any(|dx| {
            (-1..=1).any(|dz| {
                w.chunks
                    .get(&(cx + dx, cz + dz))
                    .is_some_and(|ch| !ch.replaced_blocks.is_empty())
            })
        });
        let grid = padded_ids(w, cx, sy, cz);
        const STRIDE: [isize; 6] = [
            -((PAD * PAD) as isize),
            (PAD * PAD) as isize,
            -(PAD as isize),
            PAD as isize,
            -1,
            1,
        ];
        for ly in 0..16usize {
            for lz in 0..16usize {
                for lx in 0..16usize {
                    let p = ((ly + 1) * PAD + lz + 1) * PAD + lx + 1;
                    let id = grid[p];
                    if id == 0 {
                        continue;
                    }
                    let (x, y, z) = (
                        cx * 16 + lx as i32,
                        sy * 16 + ly as i32,
                        cz * 16 + lz as i32,
                    );
                    if exact && chunk.replaced_blocks.contains(&(x, y, z)) {
                        continue;
                    }
                    let def = &w.defs[id as usize];
                    let neighbour = |dir: usize| grid[(p as isize + STRIDE[dir]) as usize];
                    let opaque_bits = || {
                        (0..6).fold(0u16, |bits, dir| {
                            let n = neighbour(dir);
                            if n != 0 && w.defs[n as usize].opaque {
                                bits | 1 << dir
                            } else {
                                bits
                            }
                        })
                    };
                    // Most cells are buried opaque blocks: reject them first.
                    if def.opaque && def.fluid.is_none() && !exact && opaque_bits() == 63 {
                        continue;
                    }
                    if let Some(fluid) = &def.fluid {
                        self.fluid(x, y, z, fluid);
                    }
                    if def.fluid_only {
                        continue;
                    }
                    let model = def.model_at(x, y, z);
                    if model.is_none() && def.first_invisible {
                        continue;
                    }
                    let mut mask = if exact {
                        block_cull_mask(w, def, model, x, y, z, id)
                    } else {
                        let mut mask = 0;
                        if def.cull_same_neighbor {
                            for dir in 0..6 {
                                let n = neighbour(dir);
                                if n == id || (def.is_water && w.defs[n as usize].is_water) {
                                    mask |= 1 << dir;
                                }
                            }
                        }
                        if let Some(dirs) = model.map(|m| m.cullface_dirs).filter(|&d| d != 0) {
                            mask |= (opaque_bits() & u16::from(dirs)) << 6;
                        }
                        mask
                    };
                    // Cull interior leaf faces so a forest stays small.
                    if crate::assets::is_leaves_name(&def.name) {
                        for dir in 0..6 {
                            if neighbour(dir) == id {
                                mask |= 1 << dir;
                            }
                        }
                    }
                    if mask & 63 == 63 || mask >> 6 == 63 {
                        continue;
                    }
                    match model {
                        Some(model) => self.model(
                            model,
                            Affine3x4::translation(x as f64, y as f64, z as f64),
                            [x, y, z],
                            mask,
                            None,
                        ),
                        None => self.fallback_cube(def, [x, y, z], mask),
                    }
                }
            }
        }
        // Down faces of the lowest loaded layer face the void.
        let bottom = w.min_y;
        self.faces.retain(|f| {
            !(f.axis[1] < 0
                && f.flags & ENTITY == 0
                && f.o[1] <= bottom as f32 + 1e-3
                && f.e1[1] == 0.
                && f.e2[1] == 0.)
        });
    }

    fn fallback_cube(&mut self, def: &crate::world::BlockDef, [x, y, z]: [i32; 3], mask: u16) {
        let tex = self.textures.plain(def.fallback_color);
        let flags = if def.light_level >= 12 {
            EMISSIVE
        } else {
            SHADE
        } | if def.transparent { TRANSLUCENT } else { 0 };
        for fi in 0..6 {
            if mask & (1 << fi) != 0 || mask & (1 << (fi + 6)) != 0 {
                continue;
            }
            let axis = [1, 2, 0][fi / 2];
            let sign = if fi % 2 == 0 { -1. } else { 1. };
            self.push_box_face(
                [x as f32, y as f32, z as f32],
                [1.; 3],
                axis,
                sign,
                [x, y, z],
                tex,
                flags,
                TintKind::None,
                [255; 3],
                [[0.5; 2]; 4],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_box_face(
        &mut self,
        min: Point,
        size: Point,
        axis: usize,
        sign: f32,
        block: [i32; 3],
        tex: u32,
        flags: u8,
        tint_kind: TintKind,
        tint: [u8; 3],
        uv: [[f32; 2]; 4],
    ) {
        let mut o = min;
        if sign > 0. {
            o[axis] += size[axis];
        }
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut e1 = [0.; 3];
        let mut e2 = [0.; 3];
        e1[a] = size[a];
        e2[b] = size[b];
        let mut normal = [0i8; 3];
        normal[axis] = sign as i8;
        let mut face = Face {
            o,
            e1,
            e2,
            uv: uv[0],
            du: [uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]],
            dv: [uv[3][0] - uv[0][0], uv[3][1] - uv[0][1]],
            color: Cell::new(UNLIT_CORNERS),
            block,
            tex,
            tint,
            axis: normal,
            tint_kind,
            flags,
        };
        let n = face.normal();
        if n[axis] * sign < 0. {
            face.flags |= FLIP;
        }
        self.faces.push(face);
    }

    fn display(&mut self, de: &DisplayEntity, cam: Camera, distance: f64) -> Option<()> {
        if !in_view_range(de, cam.x, cam.y, cam.z, distance) {
            return Some(());
        }
        let inv = billboard_matrices(de, (cam.yaw, cam.pitch)).map_or(de.inv_mat, |m| m.0);
        let Some(model) = de.model.as_ref() else {
            return Some(());
        };
        self.model(
            model,
            inv.invert()?,
            de.anchor.map(|v| v.floor() as i32),
            0,
            Some(de),
        );
        (self.faces.len() <= MAX_ENTITY_FACES).then_some(())
    }

    /// Water or lava in one cell, shaped like the ray path's `intersect_fluid`.
    fn fluid(&mut self, x: i32, y: i32, z: i32, fluid: &FluidDef) {
        let w = self.world;
        let at = |dx, dy, dz| &w.defs[w.block_id_at(x + dx, y + dy, z + dz) as usize];
        let same =
            |def: &crate::world::BlockDef| def.fluid.as_ref().is_some_and(|f| f.lava == fluid.lava);
        let capped = same(at(0, 1, 0));
        let height = |dx, dz| {
            let def = at(dx, 0, dz);
            if let Some(f) = def.fluid.as_ref().filter(|f| f.lava == fluid.lava) {
                if capped || same(at(dx, 1, dz)) {
                    1.0
                } else {
                    f.own_height()
                }
            } else if def.solid {
                -1.0
            } else {
                0.0
            }
        };
        let (north, south, west, east) = (height(0, -1), height(0, 1), height(-1, 0), height(1, 0));
        let [nw, ne, sw, se] = if capped {
            [1.0; 4]
        } else {
            let h = fluid.own_height();
            [
                fluid_corner(h, north, west, || height(-1, -1)),
                fluid_corner(h, north, east, || height(1, -1)),
                fluid_corner(h, south, west, || height(-1, 1)),
                fluid_corner(h, south, east, || height(1, 1)),
            ]
        };
        let still = self.textures.id(&fluid.textures.still);
        let flow = self.textures.id(&fluid.textures.flow);
        let flags = if fluid.lava {
            EMISSIVE
        } else {
            SHADE | TRANSLUCENT
        };
        let tint_kind = if fluid.lava {
            TintKind::None
        } else {
            TintKind::Water
        };
        let base = [x as f32, y as f32, z as f32];
        let tri =
            |this: &mut Self, p: [[f64; 3]; 3], uv: [[f64; 2]; 3], tex: u32, axis: [i8; 3]| {
                let v = p.map(|q| {
                    [
                        base[0] + q[0] as f32,
                        base[1] + q[1] as f32,
                        base[2] + q[2] as f32,
                    ]
                });
                let t = uv.map(|q| [q[0] as f32, q[1] as f32]);
                let mut face = Face {
                    o: v[0],
                    e1: sub(v[1], v[0]),
                    e2: sub(v[2], v[1]),
                    uv: t[0],
                    du: [t[1][0] - t[0][0], t[1][1] - t[0][1]],
                    dv: [t[2][0] - t[1][0], t[2][1] - t[1][1]],
                    color: Cell::new(UNLIT_CORNERS),
                    block: [x, y, z],
                    tex,
                    tint: [255; 3],
                    axis,
                    tint_kind,
                    flags: flags | TRI,
                };
                let n = face.normal();
                let want = axis.map(f32::from);
                if n[0] * want[0] + n[1] * want[1] + n[2] * want[2] < 0. {
                    face.flags |= FLIP;
                }
                this.faces.push(face);
            };
        if !capped {
            // Flow depends on neighbouring levels before corner smoothing.
            let drop_to = |dx, dz| {
                let neighbor = at(dx, 0, dz);
                if let Some(f) = &neighbor.fluid {
                    if f.lava == fluid.lava {
                        return fluid.own_height() - f.own_height();
                    }
                } else if !neighbor.solid
                    && let Some(f) = &at(dx, -1, dz).fluid
                    && f.lava == fluid.lava
                {
                    return fluid.own_height() + 8.0 / 9.0 - f.own_height();
                }
                0.0
            };
            let fx = drop_to(1, 0) - drop_to(-1, 0);
            let fz = drop_to(0, 1) - drop_to(0, -1);
            let len = (fx * fx + fz * fz).sqrt();
            type Uv = Box<dyn Fn(f64, f64) -> [f64; 2]>;
            let (tex, uv): (u32, Uv) = if len > 1e-7 {
                (
                    flow,
                    Box::new(move |px, pz| {
                        let (a, b) = ((px - 0.5) * 0.5 / len, (pz - 0.5) * 0.5 / len);
                        [0.5 + a * fz - b * fx, 0.5 + a * fx + b * fz]
                    }),
                )
            } else {
                (still, Box::new(|px, pz| [px, pz]))
            };
            // Two planes share the NW-SE diagonal, as in the ray path.
            let (pnw, pne, pse, psw) = ([0., nw, 0.], [1., ne, 0.], [1., se, 1.], [0., sw, 1.]);
            let up = [0, 1, 0];
            tri(
                self,
                [pnw, pse, pne],
                [uv(0., 0.), uv(1., 1.), uv(1., 0.)],
                tex,
                up,
            );
            tri(
                self,
                [pnw, psw, pse],
                [uv(0., 0.), uv(0., 1.), uv(1., 1.)],
                tex,
                up,
            );
        }
        // Exposed sides up to the interpolated top, flow texture.
        for (neighbor, axis, start, end, a0, a1) in [
            (north, [0, 0, -1], nw, ne, [0., 0., 0.], [1., 0., 0.]),
            (south, [0, 0, 1], sw, se, [0., 0., 1.], [1., 0., 1.]),
            (west, [-1, 0, 0], nw, sw, [0., 0., 0.], [0., 0., 1.]),
            (east, [1, 0, 0], ne, se, [1., 0., 0.], [1., 0., 1.]),
        ] {
            if neighbor != 0.0 {
                continue;
            }
            let u = |along: f64| {
                if axis[2] < 0 || axis[0] > 0 {
                    1.0 - along
                } else {
                    along
                }
            };
            let tv = |y: f64| (1.0 - y) * 0.5;
            let p = |c: [f64; 3], y: f64| [c[0], y, c[2]];
            let (b0, b1, t1, t0) = (p(a0, 0.), p(a1, 0.), p(a1, end), p(a0, start));
            tri(
                self,
                [b0, b1, t1],
                [
                    [u(0.) * 0.5, tv(0.)],
                    [u(1.) * 0.5, tv(0.)],
                    [u(1.) * 0.5, tv(end)],
                ],
                flow,
                axis,
            );
            tri(
                self,
                [b0, t1, t0],
                [
                    [u(0.) * 0.5, tv(0.)],
                    [u(1.) * 0.5, tv(end)],
                    [u(0.) * 0.5, tv(start)],
                ],
                flow,
                axis,
            );
        }
        let below = at(0, -1, 0);
        if !below.solid && !same(below) {
            let down = [0, -1, 0];
            tri(
                self,
                [[0., 0., 0.], [1., 0., 0.], [1., 0., 1.]],
                [[0., 0.], [1., 0.], [1., 1.]],
                still,
                down,
            );
            tri(
                self,
                [[0., 0., 0.], [1., 0., 1.], [0., 0., 1.]],
                [[0., 0.], [1., 1.], [0., 1.]],
                still,
                down,
            );
        }
    }

    fn model(
        &mut self,
        model: &BakedModel,
        transform: Affine3x4,
        [x, y, z]: [i32; 3],
        mask: u16,
        entity: Option<&DisplayEntity>,
    ) {
        let block_ao = model.full_opaque && entity.is_none();
        for el in &model.elements {
            let pose = if el.has_rot {
                match el.inv_mat.invert() {
                    Some(m) => transform.mul(&m),
                    None => continue,
                }
            } else {
                transform
            };
            let Some(inv_pose) = pose.invert() else {
                continue;
            };
            let normals = Affine3x4::normal_matrix_from_inverse(&inv_pose);
            let b = &el.box_aabb;
            let min = [b.min_x, b.min_y, b.min_z];
            let max = [b.max_x, b.max_y, b.max_z];
            for (fi, f) in el.faces.iter().enumerate() {
                if !f.present || face_culled(f, mask) || (!el.has_rot && mask & (1 << fi) != 0) {
                    continue;
                }
                let Some(tex) = &f.tex else {
                    continue;
                };
                let axis = [1, 2, 0][fi / 2];
                let mut n = [0.; 3];
                n[axis] = if fi % 2 == 0 { -1. } else { 1. };
                let (nx, ny, nz) = normals.apply_normal(n[0], n[1], n[2]);
                let (in_x, in_y, in_z) = dominant_axis_normal(nx, ny, nz);
                let mut uv = [[0.; 2]; 4];
                let corners: [Point; 4] = std::array::from_fn(|i| {
                    let mut p = min;
                    if fi % 2 == 1 {
                        p[axis] = max[axis];
                    }
                    for a in 1..=2 {
                        if if a == 1 { i == 1 || i == 2 } else { i >= 2 } {
                            let j = (axis + a) % 3;
                            p[j] = max[j];
                        }
                    }
                    uv[i] = f.uv_at(fi, p[0], p[1], p[2], b);
                    let (a, b, c) = pose.apply_point(p[0], p[1], p[2]);
                    [a as f32, b as f32, c as f32]
                });
                let flags = if f.shade { SHADE } else { 0 }
                    | if f.emissive { EMISSIVE } else { 0 }
                    | if f.translucent { TRANSLUCENT } else { 0 }
                    | if block_ao { AO } else { 0 };
                let tex = self.textures.id(tex);
                self.push(
                    corners,
                    uv,
                    false,
                    [nx as f32, ny as f32, nz as f32],
                    [in_x as i8, in_y as i8, in_z as i8],
                    [x, y, z],
                    tex,
                    flags,
                    f.tint_kind,
                    f.tint,
                    entity,
                    f.tint_index,
                );
            }
        }
        for t in &model.tris {
            let Some(tex) = &t.tex else {
                continue;
            };
            let Some(inv) = transform.invert() else {
                return;
            };
            let normals = Affine3x4::normal_matrix_from_inverse(&inv);
            let (nx, ny, nz) = normals.apply_normal(t.n[0], t.n[1], t.n[2]);
            let (in_x, in_y, in_z) = dominant_axis_normal(nx, ny, nz);
            let p = [t.v0, t.v1, t.v2].map(|v| {
                let (a, b, c) = transform.apply_point(v[0], v[1], v[2]);
                [a as f32, b as f32, c as f32]
            });
            let flags = if t.shade { SHADE } else { 0 }
                | if t.emissive { EMISSIVE } else { 0 }
                | if t.translucent { TRANSLUCENT } else { 0 };
            let tex = self.textures.id(tex);
            self.push(
                [p[0], p[1], p[2], p[2]],
                [t.uv0, t.uv1, t.uv2, t.uv2],
                true,
                [nx as f32, ny as f32, nz as f32],
                [in_x as i8, in_y as i8, in_z as i8],
                [x, y, z],
                tex,
                flags,
                TintKind::None,
                t.tint,
                entity,
                None,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        c: [Point; 4],
        uv: [[f32; 2]; 4],
        tri: bool,
        normal: Point,
        axis: [i8; 3],
        block: [i32; 3],
        tex: u32,
        mut flags: u8,
        tint_kind: TintKind,
        tint: [f32; 3],
        entity: Option<&DisplayEntity>,
        tint_index: Option<i32>,
    ) {
        let (e2, dv) = if tri {
            (sub(c[2], c[1]), [uv[2][0] - uv[1][0], uv[2][1] - uv[1][1]])
        } else {
            (sub(c[3], c[0]), [uv[3][0] - uv[0][0], uv[3][1] - uv[0][1]])
        };
        if tri {
            flags |= TRI;
        }
        let mut face = Face {
            o: c[0],
            e1: sub(c[1], c[0]),
            e2,
            uv: uv[0],
            du: [uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]],
            dv,
            color: Cell::new(UNLIT_CORNERS),
            block,
            tex,
            tint: tint_bytes(tint),
            axis,
            tint_kind,
            flags,
        };
        let n = face.normal();
        if n[0] * normal[0] + n[1] * normal[1] + n[2] * normal[2] < 0. {
            face.flags |= FLIP;
        }
        if let Some(e) = entity {
            // Displays are lit once per frame, like the entity shaders.
            let hit = ModelHit {
                nx: f64::from(normal[0]),
                ny: f64::from(normal[1]),
                nz: f64::from(normal[2]),
                entity_light: face.flags & SHADE != 0,
                emissive: face.flags & EMISSIVE != 0,
                ..face_hit(axis.map(i32::from), face.flags & SHADE != 0, tint_kind)
            };
            let center = face.center();
            let lit = shade_hit(
                self.world,
                self.lut,
                block[0],
                block[1],
                block[2],
                &hit,
                false,
                e.brightness_override,
                Some(e.anchor),
                f64::from(center[0]),
                f64::from(center[1]),
                f64::from(center[2]),
            );
            let mut color = [lit.r, lit.g, lit.b];
            for (i, c) in color.iter_mut().enumerate() {
                if !tint_kind.is_dynamic() {
                    *c *= tint[i];
                }
                if let Some((idx, t)) = e.item_tint
                    && tint_index == Some(idx)
                {
                    *c *= t[i] as f32 / 255.;
                }
            }
            face.color.set([pack_light(color); 4]);
            face.flags |= ENTITY;
        }
        self.faces.push(face);
    }
}

fn face_hit([in_x, in_y, in_z]: [i32; 3], shade: bool, tint_kind: TintKind) -> ModelHit {
    ModelHit {
        in_x,
        in_y,
        in_z,
        shade,
        tint_kind,
        sample: Texel {
            r: 255,
            g: 255,
            b: 255,
            a: 255,
        },
        u: 0.5,
        v: 0.5,
        ..Default::default()
    }
}

// View space before clipping. After projection z, u and v hold 1/z, u/z and v/z.
#[derive(Clone, Copy, Default)]
struct Vertex {
    x: f32,
    y: f32,
    z: f32,
    u: f32,
    v: f32,
    /// Face parameters along e1 and e2, for the corner light.
    s: f32,
    t: f32,
}
impl Vertex {
    fn mix(self, b: Self, t: f32) -> Self {
        Self {
            x: self.x + (b.x - self.x) * t,
            y: self.y + (b.y - self.y) * t,
            z: self.z + (b.z - self.z) * t,
            u: self.u + (b.u - self.u) * t,
            v: self.v + (b.v - self.v) * t,
            s: self.s + (b.s - self.s) * t,
            t: self.t + (b.t - self.t) * t,
        }
    }
}

struct Frame<'a> {
    world: &'a WorldScene,
    lut: &'a [[Rgb; 16]; 16],
    /// Grows as sections intern new textures while the frame draws.
    textures: Vec<Arc<TexImage>>,
    /// Translucent faces, copied so their section mesh may be dropped.
    alpha: Vec<(f32, Face)>,
    basis: CameraBasisEcho,
    sky: &'a SkyCtx<'a>,
    reach: Reach,
    /// Terrain fog colour ([`Sky::fog_color`]).
    fog: Rgb,
    pixels: Vec<Rgb>,
    depth: Vec<f32>,
}

impl Frame<'_> {
    /// The face's corner light, computed on first use.
    fn corners(&self, face: &Face) -> [[f32; 3]; 4] {
        let c = face.color.get();
        if c[0][0] != UNLIT {
            return c.map(unpack_light);
        }
        let n = face.normal();
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        let base = ModelHit {
            nx: f64::from(n[0] / len),
            ny: f64::from(n[1] / len),
            nz: f64::from(n[2] / len),
            emissive: face.flags & EMISSIVE != 0,
            ..face_hit(
                face.axis.map(i32::from),
                face.flags & SHADE != 0,
                face.tint_kind,
            )
        };
        let center = face.center();
        let [x, y, z] = face.block;
        let corners: Corners = std::array::from_fn(|i| {
            // Just inside the corner, so the sample stays on this block.
            let (p, _) = face.corner(i);
            let p: Point = std::array::from_fn(|k| p[k] + (center[k] - p[k]) * 0.02);
            let f = |k: usize, b: i32| (p[k] - b as f32).clamp(0., 1.);
            // Face-local (u, v) of smooth_minecraft_light for this side.
            let (u, v) = match face.axis {
                [_, a, _] if a != 0 => (f(0, x), 1. - f(2, z)),
                [a, _, _] if a != 0 => (f(2, z), f(1, y)),
                _ => (f(0, x), f(1, y)),
            };
            let hit = ModelHit { u, v, ..base };
            let lit = shade_hit(
                self.world,
                self.lut,
                x,
                y,
                z,
                &hit,
                face.flags & AO != 0,
                None,
                None,
                f64::from(p[0]),
                f64::from(p[1]),
                f64::from(p[2]),
            );
            let mut c = [lit.r, lit.g, lit.b];
            if !face.tint_kind.is_dynamic() {
                for (v, t) in c.iter_mut().zip(face.tint) {
                    *v *= f32::from(t) / 255.;
                }
            }
            pack_light(c)
        });
        face.color.set(corners);
        corners.map(unpack_light)
    }

    /// Paints the opaque faces of `faces` facing the eye and keeps a copy
    /// of the translucent ones for `finish`.
    fn faces(&mut self, faces: &[Face]) {
        let eye = self.basis.eye.map(|v| v as f32);
        for face in faces {
            let n = face.normal();
            let d = sub(eye, face.o);
            if d[0] * n[0] + d[1] * n[1] + d[2] * n[2] <= 0. {
                continue;
            }
            if face.flags & TRANSLUCENT != 0 {
                self.alpha
                    .push((d[0] * d[0] + d[1] * d[1] + d[2] * d[2], face.clone()));
            } else {
                self.paint(face, false);
            }
        }
    }

    /// Sky behind the opaque scene, then translucent faces far to near.
    fn finish(&mut self, cb: &CamBasis) {
        let w = self.basis.width as usize;
        let h = self.basis.height as usize;
        // The sky is smooth: past 1440p one sample per 2x2 block keeps
        // cloud edges as sharp as at 1080p for a quarter of the cost.
        let s = if w > 2560 { 2 } else { 1 };
        for by in (0..h).step_by(s) {
            for bx in (0..w).step_by(s) {
                let cells = || {
                    (by..(by + s).min(h))
                        .flat_map(|y| (bx..(bx + s).min(w)).map(move |x| y * w + x))
                };
                if cells().all(|i| self.depth[i] != 0.) {
                    continue;
                }
                let (dx, dy, dz) = cb.ray_dir(
                    (bx as f64 + 0.5 * s as f64) * 2. / w as f64 - 1.,
                    1. - (by as f64 + 0.5 * s as f64) * 2. / h as f64,
                );
                let c = eval_sky(self.sky, cb.ox, cb.oy, cb.oz, dx, dy, dz);
                for i in cells() {
                    if self.depth[i] == 0. {
                        self.pixels[i] = c;
                    }
                }
            }
        }
        let mut alpha = std::mem::take(&mut self.alpha);
        alpha.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, face) in &alpha {
            self.paint(face, false);
        }
    }

    /// Overlay faces (see-through text layers): all blended far to near.
    fn overlay(&mut self, faces: &[Face]) {
        let eye = self.basis.eye.map(|v| v as f32);
        let mut alpha: Vec<(f32, &Face)> = faces
            .iter()
            .filter_map(|face| {
                let n = face.normal();
                let d = sub(eye, face.o);
                (d[0] * n[0] + d[1] * n[1] + d[2] * n[2] > 0.)
                    .then(|| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2], face))
            })
            .collect();
        alpha.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, face) in alpha {
            self.paint(face, true);
        }
    }

    fn paint(&mut self, f: &Face, overlay: bool) {
        let b = &self.basis;
        let translucent = f.flags & TRANSLUCENT != 0;
        let tex = &self.textures[f.tex as usize];
        let mut points = [Vertex::default(); 7];
        let mut len = 0;
        let view = |i: usize| {
            let (p, uv) = f.corner(i);
            let dot = |a: [f64; 3]| {
                (p[0] as f64 - b.eye[0]) * a[0]
                    + (p[1] as f64 - b.eye[1]) * a[1]
                    + (p[2] as f64 - b.eye[2]) * a[2]
            };
            Vertex {
                x: (dot(b.right) / b.half_w) as f32,
                y: (-dot(b.up) / b.half_h) as f32,
                z: dot(b.forward) as f32,
                u: uv[0],
                v: uv[1],
                s: if i == 1 || i == 2 { 1. } else { 0. },
                t: if i >= 2 { 1. } else { 0. },
            }
        };
        let n = f.corners();
        let mut prev = view(n - 1);
        const NEAR: f32 = 0.05;
        for i in 0..n {
            let p = view(i);
            if (prev.z < NEAR) != (p.z < NEAR) {
                points[len] = prev.mix(p, (NEAR - prev.z) / (p.z - prev.z));
                len += 1;
            }
            if p.z >= NEAR {
                points[len] = p;
                len += 1;
            }
            prev = p;
        }
        if len < 3 {
            return;
        }
        let w = b.width as usize;
        let h = b.height as usize;
        let mut min_y = h;
        let mut max_y = 0;
        let mut outside = 15;
        for p in &mut points[..len] {
            p.z = 1. / p.z;
            p.x = (1. + p.x * p.z) * (w as f32 * 0.5);
            p.y = (1. + p.y * p.z) * (h as f32 * 0.5);
            p.u *= p.z;
            p.v *= p.z;
            p.s *= p.z;
            p.t *= p.z;
            if p.x > 0. {
                outside &= !1;
            }
            if p.x < w as f32 {
                outside &= !2;
            }
            if p.y > 0. {
                outside &= !4;
            }
            if p.y < h as f32 {
                outside &= !8;
            }
            min_y = min_y.min((p.y - 0.5).ceil().max(0.) as usize);
            max_y = max_y.max((p.y - 0.5).ceil().max(0.) as usize);
        }
        if outside != 0 {
            return;
        }
        // 1/z, u/z and v/z are affine on screen: their gradients give each
        // pixel's texel footprint for mip selection.
        let (mut det, mut k) = (0f32, 1);
        let o = points[0];
        for i in 1..len - 1 {
            let (a, c) = (points[i], points[i + 1]);
            let d = (a.x - o.x) * (c.y - o.y) - (c.x - o.x) * (a.y - o.y);
            if d.abs() > det.abs() {
                (det, k) = (d, i);
            }
        }
        if det == 0. {
            return;
        }
        let (a, c) = (points[k], points[k + 1]);
        let inv = 1. / det;
        let grad = |q: fn(&Vertex) -> f32| {
            let (qa, qc) = (q(&a) - q(&o), q(&c) - q(&o));
            (
                (qa * (c.y - o.y) - qc * (a.y - o.y)) * inv,
                ((a.x - o.x) * qc - (c.x - o.x) * qa) * inv,
            )
        };
        let (tw, th) = (tex.w as f32, tex.h as f32);
        let (zx, zy) = grad(|p| p.z);
        let (gux, guy) = grad(|p| p.u);
        let (gvx, gvy) = grad(|p| p.v);
        let (gsx, gsy) = grad(|p| p.s);
        let (gtx, gty) = grad(|p| p.t);
        let (ux, uy, vx, vy) = (gux * tw, guy * tw, gvx * th, gvy * th);
        let footprint = |p: &Vertex| {
            let d = 1. / p.z;
            let (su, sv) = (p.u * d * tw, p.v * d * th);
            let fx = ((ux - su * zx) * d).powi(2) + ((vx - sv * zx) * d).powi(2);
            let fy = ((uy - su * zy) * d).powi(2) + ((vy - sv * zy) * d).powi(2);
            fx.max(fy)
        };
        // The footprint barely changes inside a face: when the corners of a
        // tall one agree on a mip level, skip the per-pixel footprint. Small
        // faces cost less per pixel than the corner check.
        let (level, fixed) = if max_y - min_y < 8 {
            (0, false)
        } else {
            let level = TexImage::mip_level(footprint(&points[0]));
            let corners = &points[1..len];
            (
                level,
                corners
                    .iter()
                    .all(|p| TexImage::mip_level(footprint(p)) == level),
            )
        };
        points[len] = points[0];
        for y in min_y..max_y.min(h) {
            let py = y as f32 + 0.5;
            let mut left = Vertex {
                x: f32::INFINITY,
                ..Default::default()
            };
            let mut right = Vertex {
                x: f32::NEG_INFINITY,
                ..Default::default()
            };
            for edge in points[..=len].windows(2) {
                let (a, b) = (edge[0], edge[1]);
                if (a.y > py) == (b.y > py) {
                    continue;
                }
                let p = a.mix(b, (py - a.y) / (b.y - a.y));
                if p.x < left.x {
                    left = p;
                }
                if p.x > right.x {
                    right = p;
                }
            }
            let dy = py - o.y;
            let row = Vertex {
                x: o.x,
                y: py,
                z: o.z + zy * dy,
                u: o.u + guy * dy,
                v: o.v + gvy * dy,
                s: o.s + gsy * dy,
                t: o.t + gty * dy,
            };
            let rv = 1. - py as f64 * 2. / h as f64;
            let row_dir: [f64; 3] = std::array::from_fn(|i| b.forward[i] + rv * b.half_h * b.up[i]);
            // A display face thinner than a pixel (a distant beacon beam)
            // would hit pixel centres only here and there: draw it one
            // pixel wide, blended by the share of the pixel it covers.
            let span = right.x - left.x;
            let (x0, x1, cover) = if f.flags & ENTITY != 0 && span < 1. {
                let mid = ((left.x + right.x) * 0.5).floor().max(0.) as usize;
                (mid, (mid + 1).min(w), span.max(0.))
            } else {
                let x0 = (left.x - 0.5).ceil().max(0.) as usize;
                (x0, w.min((right.x - 0.5).ceil().max(0.) as usize), 1.)
            };
            for x in x0..x1 {
                let idx = y * w + x;
                let dx = x as f32 + 0.5 - o.x;
                let p = Vertex {
                    z: row.z + zx * dx,
                    u: row.u + gux * dx,
                    v: row.v + gvx * dx,
                    s: row.s + gsx * dx,
                    t: row.t + gtx * dx,
                    ..row
                };
                // Coplanar faces of one model tie up to rounding; the later one
                // wins, as under the client's LEQUAL test, instead of speckling.
                if !overlay && p.z < self.depth[idx] * (1. - 1e-5) {
                    continue;
                }
                let d = 1. / p.z;
                // Depth along the view axis times the pixel ray's
                // cylindrical length; nothing past the render distance
                // is drawn, as the client draws no chunk there.
                let ru = (x as f64 + 0.5) * 2. / w as f64 - 1.;
                let k = ru * b.half_w;
                let dir: [f64; 3] = std::array::from_fn(|i| row_dir[i] + k * b.right[i]);
                let cyl = self.reach.dist(d as f64, dir);
                if cyl >= self.reach.h {
                    continue;
                }
                let level = if fixed {
                    level
                } else {
                    TexImage::mip_level(footprint(&p))
                };
                let texel = tex.sample_level(p.u * d, p.v * d, level);
                if texel.a == 0 || (!translucent && texel.a <= 12) {
                    continue;
                }
                let [c0, c1, c2, c3] = self.corners(f);
                let (fs, ft) = ((p.s * d).clamp(0., 1.), (p.t * d).clamp(0., 1.));
                let color: [f32; 3] = std::array::from_fn(|k| {
                    let bot = c0[k] + (c1[k] - c0[k]) * fs;
                    let top = c3[k] + (c2[k] - c3[k]) * fs;
                    bot + (top - bot) * ft
                });
                let c = Rgb::new(
                    color[0] * texel.r as f32 / 255.,
                    color[1] * texel.g as f32 / 255.,
                    color[2] * texel.b as f32 / 255.,
                );
                let c = self.reach.fog(c, self.fog, cyl);
                if cover < 1. {
                    let alpha = if translucent {
                        texel.a as f32 / 255.
                    } else {
                        1.
                    };
                    self.pixels[idx] = self.pixels[idx].lerp(c, alpha * cover);
                } else if translucent && texel.a < 255 {
                    self.pixels[idx] = self.pixels[idx].lerp(c, texel.a as f32 / 255.);
                } else {
                    self.pixels[idx] = c;
                    if !overlay {
                        self.depth[idx] = p.z;
                    }
                }
            }
        }
    }
}

/// View volume of one camera: a box is outside when it lies wholly beyond
/// one of the four side planes or behind the eye.
struct Frustum {
    eye: [f32; 3],
    planes: [[f32; 3]; 5],
}

impl Frustum {
    fn new(cam: Camera) -> Self {
        let b = CamBasis::from_camera(cam).echo(cam);
        let f = b.forward.map(|v| v as f32);
        let r = b.right.map(|v| v as f32);
        let u = b.up.map(|v| v as f32);
        let (hw, hh) = (b.half_w as f32, b.half_h as f32);
        let plane = |a: [f32; 3], s: f32, k: f32| std::array::from_fn(|i| s * a[i] - k * f[i]);
        Self {
            eye: b.eye.map(|v| v as f32),
            planes: [
                plane(r, 1., hw),
                plane(r, -1., hw),
                plane(u, 1., hh),
                plane(u, -1., hh),
                f.map(|v| -v),
            ],
        }
    }

    fn sees(&self, min: Point, max: Point) -> bool {
        self.planes.iter().all(|n| {
            // The corner farthest into the visible side of this plane.
            let mut d = 0.;
            for i in 0..3 {
                let c = if n[i] > 0. { min[i] } else { max[i] };
                d += (c - self.eye[i]) * n[i];
            }
            d <= 0.
        })
    }
}

/// Content identity of a section mesh: its chunk and the eight around it
/// (culling, smooth light and biome blending read up to one chunk away).
fn neighbourhood_stamp(world: &WorldScene, cx: i32, cz: i32) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for dz in -1..=1 {
        for dx in -1..=1 {
            let c = world
                .chunks
                .get(&(cx + dx, cz + dz))
                .map_or(0, |ch| ch.content);
            h = (h ^ c).wrapping_mul(0x100_0000_01b3).rotate_left(29);
        }
    }
    h
}

impl Cache {
    pub(crate) fn render(
        &mut self,
        scene: &Arc<WorldScene>,
        assets: Option<&AssetPack>,
        cam: Camera,
        env: Environment,
        distance: f64,
        panorama: bool,
    ) -> Option<Result<Vec<u8>, String>> {
        self.render_rgb(scene, assets, cam, env, distance, panorama)
            .map(|rgb| encode_png(cam, &rgb))
    }

    /// Sections `cams` may see within view reach, near-first, with the
    /// stamp their mesh must carry. Cached meshes test their exact bounds,
    /// others the section box.
    fn visible(&mut self, scene: &WorldScene, cams: &[Camera]) -> Vec<((i32, i32, i32), u64)> {
        let frusta: Vec<_> = cams.iter().map(|&c| Frustum::new(c)).collect();
        let eye = [cams[0].x, cams[0].y, cams[0].z].map(|v| v as f32);
        let reach = view_reach(
            scene,
            cams[0].x,
            cams[0].y,
            cams[0].z,
            cams[0].view_blocks(),
        );
        let mut visible = Vec::new();
        for (&(cx, cz), ch) in &scene.chunks {
            let mut stamp = None;
            for (&sy, sec) in &ch.sections {
                if sec.blocks.is_none() && sec.uniform == 0 {
                    continue;
                }
                let key = (cx, sy, cz);
                let stamp = *stamp.get_or_insert_with(|| neighbourhood_stamp(scene, cx, cz));
                let (min, max) = match self.sections.get(&key) {
                    Some(m) if m.stamp == stamp && m.faces.is_empty() => continue,
                    Some(m) if m.stamp == stamp => (m.min, m.max),
                    _ => {
                        let lo = [cx, sy, cz].map(|v| (v * 16) as f32 - PROTRUDE);
                        (lo, lo.map(|v| v + 16. + 2. * PROTRUDE))
                    }
                };
                if near_eye(eye, reach, min, max) && frusta.iter().any(|f| f.sees(min, max)) {
                    visible.push((key, stamp));
                }
            }
        }
        let dist = |k: &(i32, i32, i32)| {
            let c = [k.0, k.1, k.2].map(|v| (v * 16 + 8) as f32);
            (0..3).map(|i| (c[i] - eye[i]).powi(2)).sum::<f32>()
        };
        visible.sort_by_cached_key(|(k, _)| dist(k).to_bits());
        visible
    }

    /// Meshes one section.
    fn build(
        &mut self,
        scene: &WorldScene,
        lut: &[[Rgb; 16]; 16],
        key: (i32, i32, i32),
        stamp: u64,
    ) -> SectionMesh {
        let mut builder = Builder {
            world: scene,
            lut,
            textures: &mut self.textures,
            faces: Vec::new(),
        };
        builder.section(key.0, key.1, key.2);
        let mut faces = builder.faces;
        faces.shrink_to_fit();
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for f in &faces {
            for i in 0..f.corners() {
                let (p, _) = f.corner(i);
                for k in 0..3 {
                    min[k] = min[k].min(p[k]);
                    max[k] = max[k].max(p[k]);
                }
            }
        }
        SectionMesh {
            stamp,
            faces,
            min,
            max,
            used: self.clock,
        }
    }

    /// Caches a mesh this frame built when the budget has room, evicting
    /// sections this frame does not draw (least recently used first).
    /// Returns false when the mesh was not kept.
    fn keep(
        &mut self,
        key: (i32, i32, i32),
        mesh: SectionMesh,
        victims: &mut std::collections::VecDeque<(i32, i32, i32)>,
    ) -> bool {
        let need = mesh.bytes();
        if let Some(old) = self.sections.remove(&key) {
            self.bytes -= old.bytes();
        }
        while self.bytes + need > self.budget {
            let Some(victim) = victims.pop_front() else {
                break;
            };
            if let Some(m) = self.sections.get(&victim)
                && m.used != self.clock
            {
                self.bytes -= m.bytes();
                self.sections.remove(&victim);
            }
        }
        // Empty meshes cost nothing and spare rebuilding sky-only sections.
        if self.bytes + need > self.budget && !mesh.faces.is_empty() {
            return false;
        }
        self.bytes += need;
        self.sections.insert(key, mesh);
        true
    }

    /// Drops least recently used sections beyond the byte budget, never the
    /// ones the current frame draws.
    fn evict(&mut self) {
        if self.bytes <= self.budget {
            return;
        }
        let mut old: Vec<_> = self
            .sections
            .iter()
            .filter(|(_, m)| m.used != self.clock)
            .map(|(&k, m)| (m.used, k))
            .collect();
        old.sort_unstable();
        for (_, key) in old {
            if self.bytes <= self.budget {
                break;
            }
            if let Some(m) = self.sections.remove(&key) {
                self.bytes -= m.bytes();
            }
        }
    }

    /// Raw RGB8 rows for `cam`; `None` when the raster path cannot draw this scene.
    pub(crate) fn render_rgb(
        &mut self,
        scene: &Arc<WorldScene>,
        assets: Option<&AssetPack>,
        cam: Camera,
        env: Environment,
        distance: f64,
        panorama: bool,
    ) -> Option<Vec<u8>> {
        let started = std::time::Instant::now();
        let sky = SkyCtx {
            distance,
            view: cam.view_blocks(),
            clouds: assets.and_then(|a| a.clouds.as_ref()),
            sky: env.sky(),
        };
        let lut = if cam.night_vision {
            minecraft_night_vision_lightmap()
        } else {
            &build_lightmap(&sky.sky)
        };
        // Baked display text creates a fresh texture per section rebuild, and
        // the list otherwise lives for the whole worker; drop textures and
        // the meshes using them together when they no longer fit the budget.
        let tex_bytes: usize = self.textures.list.iter().map(|t| t.w * t.h * 4).sum();
        if tex_bytes > TEXTURE_BUDGET_BYTES {
            self.textures = Textures::default();
            self.sections.clear();
            self.bytes = 0;
        }
        // Face colours hold the old light: relight lazily.
        if self.lighting != Some((env, cam.night_vision)) {
            self.lighting = Some((env, cam.night_vision));
            for m in self.sections.values() {
                for f in &m.faces {
                    f.color.set(UNLIT_CORNERS);
                }
            }
        }
        self.scene = Arc::downgrade(scene);
        let cams: Vec<Camera> = if panorama {
            panorama_cameras(cam).to_vec()
        } else {
            vec![cam]
        };
        self.clock += 1;
        let order = self.visible(scene, &cams);
        let mut entities = Builder {
            world: scene,
            lut,
            textures: &mut self.textures,
            faces: Vec::new(),
        };
        for (&key, ch) in &scene.chunks {
            for de in &ch.displays {
                if key
                    == (
                        floor_div16(de.bounds.min_x.floor() as i32),
                        floor_div16(de.bounds.min_z.floor() as i32),
                    )
                {
                    entities.display(de, cam, distance)?;
                }
            }
        }
        let entity_faces = entities.faces;
        let mut overlays = Builder {
            world: scene,
            lut,
            textures: &mut self.textures,
            faces: Vec::new(),
        };
        for de in &scene.overlays {
            overlays.display(de, cam, distance)?;
        }
        let overlay_faces = overlays.faces;
        let mut frames: Vec<(Frame, Frustum, CamBasis)> = cams
            .iter()
            .map(|&c| {
                let (w, h) = (c.width as usize, c.height as usize);
                let cb = CamBasis::from_camera(c);
                let frame = Frame {
                    world: scene,
                    lut,
                    textures: Vec::new(),
                    alpha: Vec::new(),
                    basis: cb.echo(c),
                    sky: &sky,
                    reach: view_reach(scene, c.x, c.y, c.z, c.view_blocks()),
                    fog: sky.sky.fog_color(c.view_blocks()),
                    pixels: vec![Rgb::default(); w * h],
                    depth: vec![0.; w * h],
                };
                (frame, Frustum::new(c), cb)
            })
            .collect();
        // Sections drawn by this frame are never evicted for its own meshes;
        // the others go least recently used first.
        let drawn: rustc_hash::FxHashSet<_> = order.iter().map(|(k, _)| *k).collect();
        let mut victims: Vec<_> = self
            .sections
            .iter()
            .filter(|(k, _)| !drawn.contains(k))
            .map(|(&k, m)| (m.used, k))
            .collect();
        victims.sort_unstable();
        let mut victims: std::collections::VecDeque<_> =
            victims.into_iter().map(|(_, k)| k).collect();
        let eye = [cams[0].x, cams[0].y, cams[0].z].map(|v| v as f32);
        let reach = view_reach(
            scene,
            cams[0].x,
            cams[0].y,
            cams[0].z,
            cams[0].view_blocks(),
        );
        let (mut built, mut cached, mut streamed, mut faces) = (0, 0, 0, 0);
        let mut deferred = 0;
        let mut mesh_time = std::time::Duration::ZERO;
        for (key, stamp) in order {
            let fresh = self.sections.get(&key).is_some_and(|m| m.stamp == stamp);
            // Past the deadline only meshes already built are drawn; sections
            // come near-first, so what is left is the far end.
            if !fresh
                && self
                    .deadline
                    .is_some_and(|d| std::time::Instant::now() >= d)
            {
                deferred += 1;
                continue;
            }
            let own = if fresh {
                None
            } else {
                let t = std::time::Instant::now();
                let mesh = self.build(scene, lut, key, stamp);
                mesh_time += t.elapsed();
                built += 1;
                Some(mesh)
            };
            let textures = &self.textures.list;
            let mesh = own.as_ref().unwrap_or_else(|| &self.sections[&key]);
            if !mesh.faces.is_empty() && near_eye(eye, reach, mesh.min, mesh.max) {
                for (frame, frustum, _) in &mut frames {
                    if frustum.sees(mesh.min, mesh.max) {
                        if frame.textures.len() < textures.len() {
                            frame
                                .textures
                                .extend_from_slice(&textures[frame.textures.len()..]);
                        }
                        frame.faces(&mesh.faces);
                    }
                }
                faces += mesh.faces.len();
                if fresh {
                    cached += 1;
                }
            }
            match own {
                Some(mesh) => {
                    if !self.keep(key, mesh, &mut victims) {
                        streamed += 1;
                    }
                }
                None => {
                    if let Some(m) = self.sections.get_mut(&key) {
                        m.used = self.clock;
                    }
                }
            }
        }
        let meshed = std::time::Instant::now();
        let textures = &self.textures.list;
        let images: Vec<Vec<Rgb>> = frames
            .into_iter()
            .map(|(mut frame, _, cb)| {
                if frame.textures.len() < textures.len() {
                    frame
                        .textures
                        .extend_from_slice(&textures[frame.textures.len()..]);
                }
                frame.faces(&entity_faces);
                frame.finish(&cb);
                frame.overlay(&overlay_faces);
                frame.pixels
            })
            .collect();
        faces += entity_faces.len();
        let (w, h) = (cam.width as usize, cam.height as usize);
        let pixels = if panorama {
            let mut images = images.into_iter();
            panorama_pixels(cam, |_| images.next().expect("one image per cube face"))
        } else {
            images.into_iter().next().expect("one camera")
        };
        let mut buf = Vec::with_capacity(w * h * 3);
        for c in pixels {
            buf.extend_from_slice(&[to_u8(c.r), to_u8(c.g), to_u8(c.b)]);
        }
        self.evict();
        self.stats.sections_built = built;
        self.stats.sections_cached = cached;
        self.stats.sections_streamed = streamed;
        self.stats.sections_deferred = deferred;
        self.stats.faces = faces;
        // Meshing and section drawing interleave: mesh time is the builds,
        // draw time the rest of the frame.
        self.stats.mesh_ms = mesh_time.as_millis() as u64;
        self.stats.draw_ms =
            (meshed.duration_since(started) - mesh_time + meshed.elapsed()).as_millis() as u64;
        self.stats.mesh_mib = self.bytes >> 20;
        Some(buf)
    }
}

/// Whether a box comes within the cylindrical render distance of the eye.
fn near_eye(eye: [f32; 3], reach: Reach, min: Point, max: Point) -> bool {
    let gap = |i: usize| f64::from((min[i] - eye[i]).max(eye[i] - max[i]).max(0.));
    gap(0).powi(2) + gap(2).powi(2) <= reach.h * reach.h && gap(1) <= reach.h + reach.vgap
}

/// Field of view of each cube face of a panorama, with a one-pixel guard band.
fn panorama_cameras(cam: Camera) -> [Camera; 6] {
    let n = cam.width as usize / 4 + 2;
    let fov = 2. * (n as f64 / (n - 2) as f64).atan().to_degrees();
    [
        (0., 0.),
        (90., 0.),
        (180., 0.),
        (-90., 0.),
        (0., -90.),
        (0., 90.),
    ]
    .map(|(yaw, pitch)| Camera {
        yaw: cam.yaw + yaw,
        pitch,
        fov,
        width: n as u32,
        height: n as u32,
        ..cam
    })
}

// Keep one display orientation and one mesh across all six faces. A one-pixel
// guard band lets bilinear samples straddle cube edges without clamping to them.
fn panorama_pixels(cam: Camera, mut draw: impl FnMut(Camera) -> Vec<Rgb>) -> Vec<Rgb> {
    let w = cam.width as usize;
    let h = cam.height as usize;
    let n = w / 4 + 2;
    let faces = panorama_cameras(cam).map(&mut draw);
    // In camera-local space the cube axes are fixed. Factor the spherical
    // angles by column and row instead of evaluating trig for every pixel.
    let columns: Vec<_> = (0..w)
        .map(|x| {
            let longitude = (2. * (x as f64 + 0.5) / w as f64 - 1.) * std::f64::consts::PI;
            longitude.sin_cos()
        })
        .collect();
    let mut pixels = Vec::with_capacity(w * h);
    let mid = 0.5 * (n - 1) as f64;
    for y in 0..h {
        let latitude = (0.5 - (y as f64 + 0.5) / h as f64) * std::f64::consts::PI;
        let (up, horizontal) = latitude.sin_cos();
        for &(sin, cos) in &columns {
            let x = sin * horizontal;
            let z = cos * horizontal;
            let (side, right, vertical, depth) = if up.abs() > x.abs().max(z.abs()) {
                if up > 0. {
                    (4, x, -z, up)
                } else {
                    (5, x, z, -up)
                }
            } else if x.abs() > z.abs() {
                if x > 0. {
                    (1, -z, up, x)
                } else {
                    (3, z, up, -x)
                }
            } else if z > 0. {
                (0, x, up, z)
            } else {
                (2, -x, up, -z)
            };
            let face = &faces[side];
            let scale = 0.5 * (n - 2) as f64 / depth;
            let fx = mid + scale * right;
            let fy = mid - scale * vertical;
            let index = fy as usize * n + fx as usize;
            let row = |i: usize| face[i].lerp(face[i + 1], fx.fract() as f32);
            pixels.push(row(index).lerp(row(index + n), fy.fract() as f32));
        }
    }
    pixels
}
