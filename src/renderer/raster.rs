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
const AXIS_ALIGNED: u8 = 128;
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

struct PrebakedFace {
    cull_mask: u16,
    o: Point,
    e1: Point,
    e2: Point,
    uv: [f32; 2],
    du: [f32; 2],
    dv: [f32; 2],
    tex: u32,
    tint: [u8; 3],
    axis: [i8; 3],
    tint_kind: TintKind,
    flags: u8,
}

struct PrebakedModel {
    owner: Weak<BakedModel>,
    faces: Vec<PrebakedFace>,
    has_slow: bool,
}

/// Cached section meshes; see the module docs.
pub(crate) struct Cache {
    scene: Weak<WorldScene>,
    lighting: Option<(Environment, bool)>,
    textures: Textures,
    prebaked: FxHashMap<usize, PrebakedModel>,
    sections: FxHashMap<(i32, i32, i32), SectionMesh>,
    padded: Box<[u16; PAD * PAD * PAD]>,
    replaced: Box<[bool; PAD * PAD * PAD]>,
    scratch_faces: Vec<Face>,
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

const DEFAULT_MESH_BYTES: usize = 96 << 20;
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
            prebaked: FxHashMap::default(),
            sections: FxHashMap::default(),
            padded: Box::new([0u16; PAD * PAD * PAD]),
            replaced: Box::new([false; PAD * PAD * PAD]),
            scratch_faces: Vec::new(),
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
    prebaked: &'a mut FxHashMap<usize, PrebakedModel>,
    faces: Vec<Face>,
}

/// Cells of a section plus a one-cell border taken from the six face
/// neighbours, so culling reads plain arrays.
const PAD: usize = 18;

fn fill_padded_ids(
    grid: &mut [u16; PAD * PAD * PAD],
    world: &WorldScene,
    cx: i32,
    sy: i32,
    cz: i32,
) {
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
        match &sec.blocks {
            Some(crate::world::Blocks::Narrow { palette, cells }) => {
                for y in 0..16usize {
                    for z in 0..16usize {
                        let src = (y << 8) | (z << 4);
                        let dst = ((y + 1) * PAD + (z + 1)) * PAD + 1;
                        for x in 0..16usize {
                            grid[dst + x] = palette[usize::from(cells[src + x])];
                        }
                    }
                }
            }
            Some(crate::world::Blocks::Wide(ids)) => {
                for y in 0..16usize {
                    for z in 0..16usize {
                        let src = (y << 8) | (z << 4);
                        let dst = ((y + 1) * PAD + (z + 1)) * PAD + 1;
                        grid[dst..dst + 16].copy_from_slice(&ids[src..src + 16]);
                    }
                }
            }
            None => {
                let u = sec.uniform;
                for y in 0..16usize {
                    for z in 0..16usize {
                        let dst = ((y + 1) * PAD + (z + 1)) * PAD + 1;
                        grid[dst..dst + 16].fill(u);
                    }
                }
            }
        }
    } else {
        for y in 0..16usize {
            for z in 0..16usize {
                let dst = ((y + 1) * PAD + (z + 1)) * PAD + 1;
                grid[dst..dst + 16].fill(0);
            }
        }
    }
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
        if let Some(sec) = section(cx + dx, sy + dy, cz + dz) {
            for a in 0..16 {
                for b in 0..16 {
                    let (x, y, z) = theirs(a, b);
                    let (px, py, pz) = ours(a, b);
                    grid[at(px, py, pz)] = sec.block_at(x as usize, y as usize, z as usize);
                }
            }
        } else {
            for a in 0..16 {
                for b in 0..16 {
                    let (px, py, pz) = ours(a, b);
                    grid[at(px, py, pz)] = 0;
                }
            }
        }
    }
}

impl Builder<'_> {
    /// Faces of one section, in the shared frame of block coordinates.
    fn section(
        &mut self,
        grid: &mut [u16; PAD * PAD * PAD],
        replaced: &mut [bool; PAD * PAD * PAD],
        cx: i32,
        sy: i32,
        cz: i32,
    ) {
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
        let x0 = cx * 16 - 1;
        let x1 = cx * 16 + 16;
        let y0 = sy * 16 - 1;
        let y1 = sy * 16 + 16;
        let z0 = cz * 16 - 1;
        let z1 = cz * 16 + 16;
        let mut replaced_indices: Vec<usize> = Vec::new();
        for (dx, dz) in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)] {
            if let Some(ch) = w.chunks.get(&(cx + dx, cz + dz))
                && !ch.replaced_blocks.is_empty()
            {
                for &(rx, ry, rz) in &ch.replaced_blocks {
                    if rx >= x0 && rx <= x1 && ry >= y0 && ry <= y1 && rz >= z0 && rz <= z1 {
                        let p = ((ry - y0) as usize * PAD + (rz - z0) as usize) * PAD
                            + (rx - x0) as usize;
                        replaced[p] = true;
                        replaced_indices.push(p);
                    }
                }
            }
        }
        let has_replaced = !replaced_indices.is_empty();
        if !has_replaced
            && sec.blocks.is_none()
            && sec.uniform != 0
            && w.defs[sec.uniform as usize].opaque
            && w.defs[sec.uniform as usize].fluid.is_none()
        {
            let all_opaque_neighbors = [
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1),
                (-1, 0, 0),
                (1, 0, 0),
            ]
            .into_iter()
            .all(|(dx, dy, dz)| {
                w.chunks
                    .get(&(cx + dx, cz + dz))
                    .and_then(|ch| ch.sections.get(&(sy + dy)))
                    .is_some_and(|n| {
                        n.blocks.is_none() && n.uniform != 0 && w.defs[n.uniform as usize].opaque
                    })
            });
            if all_opaque_neighbors {
                return;
            }
        }
        fill_padded_ids(grid, w, cx, sy, cz);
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
                    if has_replaced && replaced[p] {
                        continue;
                    }
                    let def = &w.defs[id as usize];
                    let mut ob = 0u16;
                    if has_replaced {
                        for (dir, &stride) in STRIDE.iter().enumerate() {
                            let np = (p as isize + stride) as usize;
                            let n = grid[np];
                            if n != 0 && w.defs[n as usize].opaque && !replaced[np] {
                                ob |= 1 << dir;
                            }
                        }
                    } else {
                        for (dir, &stride) in STRIDE.iter().enumerate() {
                            let n = grid[(p as isize + stride) as usize];
                            if n != 0 && w.defs[n as usize].opaque {
                                ob |= 1 << dir;
                            }
                        }
                    }
                    if def.opaque && def.fluid.is_none() && ob == 63 {
                        continue;
                    }
                    let (x, y, z) = (
                        cx * 16 + lx as i32,
                        sy * 16 + ly as i32,
                        cz * 16 + lz as i32,
                    );
                    if let Some(fluid) = &def.fluid {
                        self.fluid(grid, lx, ly, lz, x, y, z, fluid);
                    }
                    if def.fluid_only {
                        continue;
                    }
                    let model = def.model_at(x, y, z);
                    if model.is_none() && def.first_invisible {
                        continue;
                    }
                    let mut mask = 0u16;
                    if def.cull_same_neighbor {
                        for (dir, &stride) in STRIDE.iter().enumerate() {
                            let n = grid[(p as isize + stride) as usize];
                            if n == id || (def.is_water && w.defs[n as usize].is_water) {
                                mask |= 1 << dir;
                            }
                        }
                    }
                    if let Some(dirs) = model.map(|m| m.cullface_dirs).filter(|&d| d != 0) {
                        mask |= (ob & u16::from(dirs)) << 6;
                    } else if model.is_none() {
                        mask |= ob << 6;
                    }
                    if def.is_leaves {
                        for (dir, &stride) in STRIDE.iter().enumerate() {
                            let n = grid[(p as isize + stride) as usize];
                            if n != 0 && w.defs[n as usize].is_leaves {
                                mask |= 1 << dir;
                            }
                        }
                    }
                    if mask & 63 == 63 || mask >> 6 == 63 {
                        continue;
                    }
                    match model {
                        Some(model) => self.block_model(model, [x, y, z], mask),
                        None => self.fallback_cube(def, [x, y, z], mask),
                    }
                }
            }
        }
        for p in replaced_indices {
            replaced[p] = false;
        }
        let bottom = w.min_y;
        if sy * 16 <= bottom {
            self.faces.retain(|f| {
                !(f.axis[1] < 0
                    && f.flags & ENTITY == 0
                    && f.o[1] <= bottom as f32 + 1e-3
                    && f.e1[1] == 0.
                    && f.e2[1] == 0.)
            });
        }
    }

    fn fallback_cube(&mut self, def: &crate::world::BlockDef, [x, y, z]: [i32; 3], mask: u16) {
        let tex = self.textures.plain(def.fallback_color);
        let flags = AXIS_ALIGNED
            | if def.light_level >= 12 {
                EMISSIVE
            } else {
                SHADE
            }
            | if def.transparent { TRANSLUCENT } else { 0 };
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

    #[allow(clippy::too_many_arguments)]
    fn fluid(
        &mut self,
        grid: &[u16; PAD * PAD * PAD],
        lx: usize,
        ly: usize,
        lz: usize,
        x: i32,
        y: i32,
        z: i32,
        fluid: &FluidDef,
    ) {
        let w = self.world;
        let at = |dx: i32, dy: i32, dz: i32| {
            let nx = lx as i32 + dx;
            let ny = ly as i32 + dy;
            let nz = lz as i32 + dz;
            let in_face_pad = (dx == 0) as u8 + (dy == 0) as u8 + (dz == 0) as u8 >= 2;
            let in_core = (0..16).contains(&nx) && (0..16).contains(&ny) && (0..16).contains(&nz);
            let id = if in_core || in_face_pad {
                grid[((ny + 1) as usize * PAD + (nz + 1) as usize) * PAD + (nx + 1) as usize]
            } else {
                w.block_id_at(x + dx, y + dy, z + dz)
            };
            &w.defs[id as usize]
        };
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
        let below = at(0, -1, 0);
        let draw_bottom = !below.solid && !same(below);
        if capped && north != 0.0 && south != 0.0 && west != 0.0 && east != 0.0 && !draw_bottom {
            return;
        }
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
            let flat = (nw - ne).abs() < 1e-6 && (nw - sw).abs() < 1e-6 && (nw - se).abs() < 1e-6;
            if flat && len <= 1e-7 {
                let flags = flags | AXIS_ALIGNED;
                self.faces.push(Face {
                    o: [base[0], base[1] + nw as f32, base[2]],
                    e1: [0., 0., 1.],
                    e2: [1., 0., 0.],
                    uv: [0., 0.],
                    du: [0., 1.],
                    dv: [1., 0.],
                    color: Cell::new(UNLIT_CORNERS),
                    block: [x, y, z],
                    tex: still,
                    tint: [255; 3],
                    axis: [0, 1, 0],
                    tint_kind,
                    flags,
                });
            } else {
                type FluidUv = fn(f64, f64, f64, f64, f64) -> [f64; 2];
                let (tex, uv_at): (u32, FluidUv) = if len > 1e-7 {
                    (flow, |px, pz, fx, fz, len| {
                        let (a, b) = ((px - 0.5) * 0.5 / len, (pz - 0.5) * 0.5 / len);
                        [0.5 + a * fz - b * fx, 0.5 + a * fx + b * fz]
                    })
                } else {
                    (still, |px, pz, _, _, _| [px, pz])
                };
                let (pnw, pne, pse, psw) = ([0., nw, 0.], [1., ne, 0.], [1., se, 1.], [0., sw, 1.]);
                let up = [0, 1, 0];
                tri(
                    self,
                    [pnw, pse, pne],
                    [
                        uv_at(0., 0., fx, fz, len),
                        uv_at(1., 1., fx, fz, len),
                        uv_at(1., 0., fx, fz, len),
                    ],
                    tex,
                    up,
                );
                tri(
                    self,
                    [pnw, psw, pse],
                    [
                        uv_at(0., 0., fx, fz, len),
                        uv_at(0., 1., fx, fz, len),
                        uv_at(1., 1., fx, fz, len),
                    ],
                    tex,
                    up,
                );
            }
        }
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
        if draw_bottom {
            self.faces.push(Face {
                o: base,
                e1: [1., 0., 0.],
                e2: [0., 0., 1.],
                uv: [0., 0.],
                du: [1., 0.],
                dv: [0., 1.],
                color: Cell::new(UNLIT_CORNERS),
                block: [x, y, z],
                tex: still,
                tint: [255; 3],
                axis: [0, -1, 0],
                tint_kind,
                flags,
            });
        }
    }

    fn block_model(&mut self, model: &Arc<BakedModel>, [x, y, z]: [i32; 3], mask: u16) {
        let key = Arc::as_ptr(model) as usize;
        let hit = self
            .prebaked
            .get(&key)
            .is_some_and(|e| e.owner.strong_count() > 0);
        if !hit {
            if self.prebaked.len() > 8192 {
                self.prebaked.clear();
            }
            let block_ao = model.full_opaque;
            let mut faces = Vec::new();
            let mut has_slow = !model.tris.is_empty();
            for el in &model.elements {
                if el.has_rot {
                    has_slow = true;
                    continue;
                }
                let b = &el.box_aabb;
                let min = [b.min_x, b.min_y, b.min_z];
                let max = [b.max_x, b.max_y, b.max_z];
                for (fi, f) in el.faces.iter().enumerate() {
                    if !f.present {
                        continue;
                    }
                    let Some(tex) = &f.tex else {
                        continue;
                    };
                    let axis = [1, 2, 0][fi / 2];
                    let sign = if fi % 2 == 0 { -1.0f32 } else { 1.0f32 };
                    let mut normal = [0.0f32; 3];
                    normal[axis] = sign;
                    let mut axis_i8 = [0i8; 3];
                    axis_i8[axis] = sign as i8;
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
                        [p[0] as f32, p[1] as f32, p[2] as f32]
                    });
                    let e1 = sub(corners[1], corners[0]);
                    let e2 = sub(corners[3], corners[0]);
                    let cross = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ];
                    let mut flags = AXIS_ALIGNED
                        | if f.shade { SHADE } else { 0 }
                        | if f.emissive { EMISSIVE } else { 0 }
                        | if f.translucent { TRANSLUCENT } else { 0 }
                        | if block_ao { AO } else { 0 };
                    if cross[0] * normal[0] + cross[1] * normal[1] + cross[2] * normal[2] < 0. {
                        flags |= FLIP;
                    }
                    let cull_mask =
                        (1u16 << fi) | f.cullface.map_or(0, |dir| 1u16 << (6 + u16::from(dir)));
                    faces.push(PrebakedFace {
                        cull_mask,
                        o: corners[0],
                        e1,
                        e2,
                        uv: uv[0],
                        du: [uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]],
                        dv: [uv[3][0] - uv[0][0], uv[3][1] - uv[0][1]],
                        tex: self.textures.id(tex),
                        tint: tint_bytes(f.tint),
                        axis: axis_i8,
                        tint_kind: f.tint_kind,
                        flags,
                    });
                }
            }
            self.prebaked.insert(
                key,
                PrebakedModel {
                    owner: Arc::downgrade(model),
                    faces,
                    has_slow,
                },
            );
        }
        let entry = &self.prebaked[&key];
        let (bx, by, bz) = (x as f32, y as f32, z as f32);
        for pf in &entry.faces {
            if mask & pf.cull_mask != 0 {
                continue;
            }
            self.faces.push(Face {
                o: [bx + pf.o[0], by + pf.o[1], bz + pf.o[2]],
                e1: pf.e1,
                e2: pf.e2,
                uv: pf.uv,
                du: pf.du,
                dv: pf.dv,
                color: Cell::new(UNLIT_CORNERS),
                block: [x, y, z],
                tex: pf.tex,
                tint: pf.tint,
                axis: pf.axis,
                tint_kind: pf.tint_kind,
                flags: pf.flags,
            });
        }
        if entry.has_slow {
            self.model_slow(
                model,
                Affine3x4::translation(x as f64, y as f64, z as f64),
                [x, y, z],
                mask,
                None,
            );
        }
    }

    fn model_slow(
        &mut self,
        model: &BakedModel,
        transform: Affine3x4,
        [x, y, z]: [i32; 3],
        mask: u16,
        entity: Option<&DisplayEntity>,
    ) {
        let block_ao = model.full_opaque && entity.is_none();
        for el in &model.elements {
            if entity.is_none() && !el.has_rot {
                continue;
            }
            let b = &el.box_aabb;
            let min = [b.min_x, b.min_y, b.min_z];
            let max = [b.max_x, b.max_y, b.max_z];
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

    fn model(
        &mut self,
        model: &BakedModel,
        transform: Affine3x4,
        pos: [i32; 3],
        mask: u16,
        entity: Option<&DisplayEntity>,
    ) {
        self.model_slow(model, transform, pos, mask, entity);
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

#[inline(always)]
fn ceil_usize(v: f32, max: usize) -> usize {
    if v <= 0.0 {
        return 0;
    }
    if v >= max as f32 {
        return max;
    }
    let i = v as usize;
    if (i as f32) < v { i + 1 } else { i }
}

#[inline(always)]
fn floor_usize(v: f32, max: usize) -> usize {
    if v <= 0.0 {
        return 0;
    }
    if v >= max as f32 {
        return max;
    }
    v as usize
}

struct Frame<'a> {
    world: &'a WorldScene,
    lut: &'a [[Rgb; 16]; 16],
    /// Grows as sections intern new textures while the frame draws.
    textures: Vec<Arc<TexImage>>,
    /// Translucent faces, copied so their section mesh may be dropped.
    alpha: Vec<(f32, Face)>,
    basis: CameraBasisEcho,
    proj_r: [f64; 3],
    proj_u: [f64; 3],
    proj_r32: [f32; 3],
    proj_u32: [f32; 3],
    proj_f32: [f32; 3],
    fog_start: f64,
    fog_start_sq: f64,
    fog_safe: f64,
    fog_safe_sq: f64,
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
        let [x, y, z] = face.block;
        let [mut ar, mut ag, mut ab] = if face.tint_kind.is_dynamic() {
            let def = &self.world.defs[self.world.block_id_at(x, y, z) as usize];
            self.world
                .resolve_tint(face.tint_kind, def.tint_param, x, y, z)
                .unwrap_or([1.0; 3])
        } else {
            face.tint.map(|t| f32::from(t) * (1.0 / 255.0))
        };
        if face.flags & EMISSIVE != 0 {
            let packed = [pack_light([ar, ag, ab]); 4];
            face.color.set(packed);
            return packed.map(unpack_light);
        }
        let [in_x, in_y, in_z] = face.axis.map(i32::from);
        let face_shade: f32 = if face.flags & SHADE != 0 {
            if in_y > 0 {
                1.00
            } else if in_y < 0 {
                0.50
            } else if in_z != 0 {
                0.80
            } else {
                0.60
            }
        } else {
            1.00
        };
        ar *= face_shade;
        ag *= face_shade;
        ab *= face_shade;

        let center = face.center();
        let corners: Corners = if face.flags & AO != 0 {
            let [c00, c10, c01, c11] =
                smooth_minecraft_light_corners(self.world, self.lut, x, y, z, in_x, in_y, in_z);
            std::array::from_fn(|i| {
                let (p, _) = face.corner(i);
                let px = p[0] + (center[0] - p[0]) * 0.02;
                let py = p[1] + (center[1] - p[1]) * 0.02;
                let pz = p[2] + (center[2] - p[2]) * 0.02;
                let (u, v) = if in_y != 0 {
                    (
                        (px - x as f32).clamp(0., 1.),
                        1. - (pz - z as f32).clamp(0., 1.),
                    )
                } else if in_x != 0 {
                    ((pz - z as f32).clamp(0., 1.), (py - y as f32).clamp(0., 1.))
                } else {
                    ((px - x as f32).clamp(0., 1.), (py - y as f32).clamp(0., 1.))
                };
                let lit = c00.lerp(c10, u).lerp(c01.lerp(c11, u), v);
                pack_light([ar * lit.r, ag * lit.g, ab * lit.b])
            })
        } else {
            let (nx, ny, nz) = if face.flags & AXIS_ALIGNED != 0 {
                (
                    f64::from(in_x) * 0.15,
                    f64::from(in_y) * 0.15,
                    f64::from(in_z) * 0.15,
                )
            } else {
                let n = face.normal();
                let inv_len =
                    0.15 / f64::from((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12));
                (
                    f64::from(n[0]) * inv_len,
                    f64::from(n[1]) * inv_len,
                    f64::from(n[2]) * inv_len,
                )
            };
            let w = self.world;
            let lut = self.lut;
            let mut last_sample: Option<((i32, i32, i32), [u8; 3])> = None;
            std::array::from_fn(|i| {
                let (p, _) = face.corner(i);
                let sx = (f64::from(p[0] + (center[0] - p[0]) * 0.02) + nx).floor() as i32;
                let sy = (f64::from(p[1] + (center[1] - p[1]) * 0.02) + ny).floor() as i32;
                let sz = (f64::from(p[2] + (center[2] - p[2]) * 0.02) + nz).floor() as i32;
                if let Some((key, packed)) = last_sample
                    && key == (sx, sy, sz)
                {
                    return packed;
                }
                let (mut sk, mut bl) = if !w.is_opaque(sx, sy, sz) {
                    let (s, b, _) = w.light_at(sx, sy, sz);
                    (s, b)
                } else {
                    (0, 0)
                };
                if sk == 0 && bl == 0 && !w.is_opaque(x, y, z) {
                    let (s, b, _) = w.light_at(x, y, z);
                    sk = s;
                    bl = b;
                }
                if sk == 0 && bl == 0 {
                    for (dx, dy, dz) in [
                        (0, 1, 0),
                        (1, 0, 0),
                        (-1, 0, 0),
                        (0, 0, 1),
                        (0, 0, -1),
                        (0, -1, 0),
                    ] {
                        let (qx, qy, qz) = (sx + dx, sy + dy, sz + dz);
                        if !w.is_opaque(qx, qy, qz) {
                            let (s, b, _) = w.light_at(qx, qy, qz);
                            sk = sk.max(s);
                            bl = bl.max(b);
                        }
                    }
                }
                let lit = lut[sk as usize][bl as usize];
                let packed = pack_light([ar * lit.r, ag * lit.g, ab * lit.b]);
                last_sample = Some(((sx, sy, sz), packed));
                packed
            })
        };
        face.color.set(corners);
        corners.map(unpack_light)
    }

    fn faces(&mut self, faces: &[Face]) {
        let eye = self.basis.eye.map(|v| v as f32);
        for face in faces {
            let facing = if face.flags & AXIS_ALIGNED != 0 {
                let a = face.axis;
                if a[1] != 0 {
                    (eye[1] - face.o[1]) * f32::from(a[1]) > 0.
                } else if a[0] != 0 {
                    (eye[0] - face.o[0]) * f32::from(a[0]) > 0.
                } else {
                    (eye[2] - face.o[2]) * f32::from(a[2]) > 0.
                }
            } else {
                let n = face.normal();
                let d = sub(eye, face.o);
                d[0] * n[0] + d[1] * n[1] + d[2] * n[2] > 0.
            };
            if !facing {
                continue;
            }
            if face.flags & TRANSLUCENT != 0 {
                let d = sub(eye, face.o);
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
        let alpha = std::mem::take(&mut self.alpha);
        if !alpha.is_empty() {
            let mut order: Vec<(f32, usize)> = alpha
                .iter()
                .enumerate()
                .map(|(i, (d, _))| (*d, i))
                .collect();
            order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            for (_, i) in order {
                self.paint(&alpha[i].1, false);
            }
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

        let ox = f64::from(f.o[0]) - b.eye[0];
        let oy = f64::from(f.o[1]) - b.eye[1];
        let oz = f64::from(f.o[2]) - b.eye[2];
        let vx0 = (ox * self.proj_r[0] + oy * self.proj_r[1] + oz * self.proj_r[2]) as f32;
        let vy0 = (ox * self.proj_u[0] + oy * self.proj_u[1] + oz * self.proj_u[2]) as f32;
        let vz0 = (ox * b.forward[0] + oy * b.forward[1] + oz * b.forward[2]) as f32;
        let dx1 =
            f.e1[0] * self.proj_r32[0] + f.e1[1] * self.proj_r32[1] + f.e1[2] * self.proj_r32[2];
        let dy1 =
            f.e1[0] * self.proj_u32[0] + f.e1[1] * self.proj_u32[1] + f.e1[2] * self.proj_u32[2];
        let dz1 =
            f.e1[0] * self.proj_f32[0] + f.e1[1] * self.proj_f32[1] + f.e1[2] * self.proj_f32[2];
        let dx2 =
            f.e2[0] * self.proj_r32[0] + f.e2[1] * self.proj_r32[1] + f.e2[2] * self.proj_r32[2];
        let dy2 =
            f.e2[0] * self.proj_u32[0] + f.e2[1] * self.proj_u32[1] + f.e2[2] * self.proj_u32[2];
        let dz2 =
            f.e2[0] * self.proj_f32[0] + f.e2[1] * self.proj_f32[1] + f.e2[2] * self.proj_f32[2];

        let raw_verts = [
            Vertex {
                x: vx0,
                y: vy0,
                z: vz0,
                u: f.uv[0],
                v: f.uv[1],
                s: 0.,
                t: 0.,
            },
            Vertex {
                x: vx0 + dx1,
                y: vy0 + dy1,
                z: vz0 + dz1,
                u: f.uv[0] + f.du[0],
                v: f.uv[1] + f.du[1],
                s: 1.,
                t: 0.,
            },
            Vertex {
                x: vx0 + dx1 + dx2,
                y: vy0 + dy1 + dy2,
                z: vz0 + dz1 + dz2,
                u: f.uv[0] + f.du[0] + f.dv[0],
                v: f.uv[1] + f.du[1] + f.dv[1],
                s: 1.,
                t: 1.,
            },
            Vertex {
                x: vx0 + dx2,
                y: vy0 + dy2,
                z: vz0 + dz2,
                u: f.uv[0] + f.dv[0],
                v: f.uv[1] + f.dv[1],
                s: 0.,
                t: 1.,
            },
        ];
        let n = f.corners();
        let mut prev = raw_verts[n - 1];
        const NEAR: f32 = 0.05;
        for &p in &raw_verts[..n] {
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
        let half_w_px = w as f32 * 0.5;
        let half_h_px = h as f32 * 0.5;
        let wf = w as f32;
        let hf = h as f32;
        let mut min_x = w;
        let mut max_x = 0usize;
        let mut min_y = h;
        let mut max_y = 0usize;
        let mut outside = 15u8;
        for p in &mut points[..len] {
            p.z = 1. / p.z;
            p.x = (1. + p.x * p.z) * half_w_px;
            p.y = (1. + p.y * p.z) * half_h_px;
            p.u *= p.z;
            p.v *= p.z;
            p.s *= p.z;
            p.t *= p.z;
            if p.x > 0. {
                outside &= !1;
            }
            if p.x < wf {
                outside &= !2;
            }
            if p.y > 0. {
                outside &= !4;
            }
            if p.y < hf {
                outside &= !8;
            }
            let cx = ceil_usize(p.x - 0.5, w);
            let cy = ceil_usize(p.y - 0.5, h);
            min_x = min_x.min(cx);
            max_x = max_x.max(cx);
            min_y = min_y.min(cy);
            max_y = max_y.max(cy);
        }
        if outside != 0 || min_y >= max_y || (f.flags & ENTITY == 0 && min_x >= max_x) {
            return;
        }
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
        let dy_co = c.y - o.y;
        let dy_ao = a.y - o.y;
        let dx_ao = a.x - o.x;
        let dx_co = c.x - o.x;
        let grad = |qa: f32, qc: f32| {
            (
                (qa * dy_co - qc * dy_ao) * inv,
                (dx_ao * qc - dx_co * qa) * inv,
            )
        };
        let (tw, th) = (tex.w as f32, tex.h as f32);
        let (zx, zy) = grad(a.z - o.z, c.z - o.z);
        let (gux, guy) = grad(a.u - o.u, c.u - o.u);
        let (gvx, gvy) = grad(a.v - o.v, c.v - o.v);
        let (gsx, gsy) = grad(a.s - o.s, c.s - o.s);
        let (gtx, gty) = grad(a.t - o.t, c.t - o.t);
        let (ux, uy, vx, vy) = (gux * tw, guy * tw, gvx * th, gvy * th);
        let footprint = |p: &Vertex| {
            let d = 1. / p.z;
            let (su, sv) = (p.u * d * tw, p.v * d * th);
            let fx = ((ux - su * zx) * d).powi(2) + ((vx - sv * zx) * d).powi(2);
            let fy = ((uy - su * zy) * d).powi(2) + ((vy - sv * zy) * d).powi(2);
            fx.max(fy)
        };
        let need_fog = if f.flags & ENTITY == 0
            && ox * ox + oz * oz <= self.fog_safe_sq
            && oy.abs() - self.reach.vgap <= self.fog_safe
        {
            false
        } else {
            let mut hit = false;
            for i in 0..n {
                let (p, _) = f.corner(i);
                let dx = f64::from(p[0]) - b.eye[0];
                let dy = f64::from(p[1]) - b.eye[1];
                let dz = f64::from(p[2]) - b.eye[2];
                if dx * dx + dz * dz > self.fog_start_sq
                    || dy.abs() - self.reach.vgap > self.fog_start
                {
                    hit = true;
                    break;
                }
            }
            hit
        };

        let (level, fixed) = if max_y - min_y < 8 {
            (TexImage::mip_level(footprint(&points[0])), true)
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
        let mut cached_corners: Option<[[f32; 3]; 4]> = None;
        let inv_w_2 = 2. / w as f64;
        let inv_h_2 = 2. / h as f64;
        let is_entity = f.flags & ENTITY != 0;
        points[len] = points[0];
        for y in min_y..max_y {
            let py = y as f32 + 0.5;
            let mut x_left = f32::INFINITY;
            let mut x_right = f32::NEG_INFINITY;
            for edge in points[..=len].windows(2) {
                let (ea, eb) = (edge[0], edge[1]);
                if (ea.y > py) == (eb.y > py) {
                    continue;
                }
                let x = ea.x + (eb.x - ea.x) * ((py - ea.y) / (eb.y - ea.y));
                if x < x_left {
                    x_left = x;
                }
                if x > x_right {
                    x_right = x;
                }
            }
            let span = x_right - x_left;
            let (x0, x1, cover) = if is_entity && span < 1. {
                let mid = floor_usize((x_left + x_right) * 0.5, w);
                (mid, (mid + 1).min(w), span.max(0.))
            } else {
                let x0 = ceil_usize(x_left - 0.5, w);
                (x0, ceil_usize(x_right - 0.5, w), 1.)
            };
            if x0 >= x1 {
                continue;
            }
            let dy = py - o.y;
            let dx0 = x0 as f32 + 0.5 - o.x;
            let mut pz = o.z + zy * dy + zx * dx0;
            let mut pu = o.u + guy * dy + gux * dx0;
            let mut pv = o.v + gvy * dy + gvx * dx0;
            let mut ps = o.s + gsy * dy + gsx * dx0;
            let mut pt = o.t + gty * dy + gtx * dx0;
            let row_dir: [f64; 3] = if need_fog {
                let rv = 1. - py as f64 * inv_h_2;
                [
                    b.forward[0] + rv * b.half_h * b.up[0],
                    b.forward[1] + rv * b.half_h * b.up[1],
                    b.forward[2] + rv * b.half_h * b.up[2],
                ]
            } else {
                [0.0; 3]
            };
            let row_base = y * w;
            for x in x0..x1 {
                let idx = row_base + x;
                let cur_z = pz;
                let cur_u = pu;
                let cur_v = pv;
                let cur_s = ps;
                let cur_t = pt;
                pz += zx;
                pu += gux;
                pv += gvx;
                ps += gsx;
                pt += gtx;
                if !overlay && cur_z < self.depth[idx] * (1. - 1e-5) {
                    continue;
                }
                let d = 1. / cur_z;
                let cyl = if need_fog {
                    let ru = (x as f64 + 0.5) * inv_w_2 - 1.;
                    let k = ru * b.half_w;
                    let dir = [
                        row_dir[0] + k * b.right[0],
                        row_dir[1] + k * b.right[1],
                        row_dir[2] + k * b.right[2],
                    ];
                    let cyl = self.reach.dist(d as f64, dir);
                    if cyl >= self.reach.h {
                        continue;
                    }
                    cyl
                } else {
                    0.0
                };
                let level = if fixed {
                    level
                } else {
                    let p = Vertex {
                        x: x as f32 + 0.5,
                        y: py,
                        z: cur_z,
                        u: cur_u,
                        v: cur_v,
                        s: cur_s,
                        t: cur_t,
                    };
                    TexImage::mip_level(footprint(&p))
                };
                let texel = tex.sample_level(cur_u * d, cur_v * d, level);
                if texel.a == 0 || (!translucent && texel.a <= 12) {
                    continue;
                }
                let [c0, c1, c2, c3] = *cached_corners.get_or_insert_with(|| self.corners(f));
                let (fs, ft) = ((cur_s * d).clamp(0., 1.), (cur_t * d).clamp(0., 1.));
                let lr = (c0[0] + (c1[0] - c0[0]) * fs)
                    + ((c3[0] + (c2[0] - c3[0]) * fs) - (c0[0] + (c1[0] - c0[0]) * fs)) * ft;
                let lg = (c0[1] + (c1[1] - c0[1]) * fs)
                    + ((c3[1] + (c2[1] - c3[1]) * fs) - (c0[1] + (c1[1] - c0[1]) * fs)) * ft;
                let lb = (c0[2] + (c1[2] - c0[2]) * fs)
                    + ((c3[2] + (c2[2] - c3[2]) * fs) - (c0[2] + (c1[2] - c0[2]) * fs)) * ft;
                let c = Rgb::new(
                    lr * texel.r as f32 * (1. / 255.),
                    lg * texel.g as f32 * (1. / 255.),
                    lb * texel.b as f32 * (1. / 255.),
                );
                let c = if need_fog {
                    self.reach.fog(c, self.fog, cyl)
                } else {
                    c
                };
                if cover < 1. {
                    let alpha = if translucent {
                        texel.a as f32 * (1. / 255.)
                    } else {
                        1.
                    };
                    self.pixels[idx] = self.pixels[idx].lerp(c, alpha * cover);
                } else if translucent && texel.a < 255 {
                    self.pixels[idx] = self.pixels[idx].lerp(c, texel.a as f32 * (1. / 255.));
                } else {
                    self.pixels[idx] = c;
                    if !overlay {
                        self.depth[idx] = cur_z;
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
        let mut scratch = std::mem::take(&mut self.scratch_faces);
        scratch.clear();
        let mut builder = Builder {
            world: scene,
            lut,
            textures: &mut self.textures,
            prebaked: &mut self.prebaked,
            faces: scratch,
        };
        builder.section(&mut self.padded, &mut self.replaced, key.0, key.1, key.2);
        let mut scratch = builder.faces;
        let mut faces = Vec::with_capacity(scratch.len());
        faces.append(&mut scratch);
        self.scratch_faces = scratch;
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
            studio: false,
        };
        let lut = if cam.night_vision {
            minecraft_night_vision_lightmap()
        } else {
            &build_lightmap(&sky.sky)
        };
        // Baked display text creates a fresh texture per section rebuild, and
        // the list otherwise lives for the whole worker; drop textures and
        // the meshes using them together when they no longer fit the budget.
        let tex_bytes: usize = self
            .textures
            .list
            .iter()
            .filter(|t| Arc::strong_count(t) == 1)
            .map(|t| t.w * t.h * 4)
            .sum();
        if tex_bytes > TEXTURE_BUDGET_BYTES {
            self.textures = Textures::default();
            self.prebaked.clear();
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
            prebaked: &mut self.prebaked,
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
            prebaked: &mut self.prebaked,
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
                let basis = cb.echo(c);
                let proj_r = [
                    basis.right[0] / basis.half_w,
                    basis.right[1] / basis.half_w,
                    basis.right[2] / basis.half_w,
                ];
                let proj_u = [
                    -basis.up[0] / basis.half_h,
                    -basis.up[1] / basis.half_h,
                    -basis.up[2] / basis.half_h,
                ];
                let reach = view_reach(scene, c.x, c.y, c.z, c.view_blocks());
                let fog_start = reach.h - (reach.view / 10.0).clamp(4.0, 64.0);
                let fog_safe = (fog_start - 2.0).max(0.0);
                let frame = Frame {
                    world: scene,
                    lut,
                    textures: Vec::new(),
                    alpha: Vec::new(),
                    proj_r,
                    proj_u,
                    proj_r32: proj_r.map(|v| v as f32),
                    proj_u32: proj_u.map(|v| v as f32),
                    proj_f32: basis.forward.map(|v| v as f32),
                    fog_start,
                    fog_start_sq: fog_start.max(0.0) * fog_start.max(0.0),
                    fog_safe,
                    fog_safe_sq: fog_safe * fog_safe,
                    basis,
                    sky: &sky,
                    reach,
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

/// Chunks that come within `radius` blocks of `eye`, in the order their faces are listed.
#[cfg(feature = "gpu")]
pub(crate) fn chunks_near(scene: &WorldScene, eye: Camera, radius: f64) -> Vec<(i32, i32)> {
    let near = |&(cx, cz): &(i32, i32)| {
        let gap = |v: f64, c: i32| {
            let low = f64::from(c * 16);
            (low - v).max(v - low - 16.).max(0.)
        };
        gap(eye.x, cx).hypot(gap(eye.z, cz)) <= radius
    };
    let mut keys: Vec<_> = scene.chunks.keys().copied().filter(near).collect();
    keys.sort_unstable();
    keys
}

/// Chunks that one thread cuts into triangles at a time.
#[cfg(feature = "gpu")]
const CHUNKS_AT_ONCE: usize = 32;

/// The blocks of every chunk as triangles that count from the corner of that chunk.
#[cfg(feature = "gpu")]
pub(crate) fn blocks(
    scene: &WorldScene,
    keys: &[(i32, i32)],
    images: &mut crate::mesh::Textures,
) -> Vec<crate::mesh::Mesh> {
    let groups: Vec<_> = keys
        .par_chunks(CHUNKS_AT_ONCE)
        .map(|keys| {
            let mut cache = Cache::default();
            let mut images = crate::mesh::Textures::default();
            let mut builder = Builder::new(scene, &mut cache.textures, &mut cache.prebaked);
            let cut = |&(cx, cz): &(i32, i32)| {
                for &sy in scene.chunks[&(cx, cz)].sections.keys() {
                    builder.section(&mut cache.padded, &mut cache.replaced, cx, sy, cz);
                }
                let mut mesh = crate::mesh::Mesh::default();
                let corner = [f64::from(cx * 16), 0., f64::from(cz * 16)];
                builder.settle(corner, &mut mesh, &mut images);
                mesh
            };
            let meshes: Vec<_> = keys.iter().map(cut).collect();
            (meshes, images)
        })
        .collect();
    let mut found = Vec::with_capacity(keys.len());
    for (meshes, own) in groups {
        let ids: Vec<u32> = own.list.iter().map(|image| images.id(image)).collect();
        found.extend(meshes.into_iter().map(|mut mesh| {
            mesh.renumber(&ids);
            mesh
        }));
    }
    found
}

/// The displays of these chunks that are seen from `eye` within `radius`, moved so that `origin`
/// is at zero.
#[cfg(feature = "gpu")]
pub(crate) fn displays(
    scene: &WorldScene,
    keys: &[(i32, i32)],
    (eye, radius): (Camera, f64),
    origin: [f64; 3],
    into: &mut crate::mesh::Mesh,
    images: &mut crate::mesh::Textures,
) {
    let mut cache = Cache::default();
    let mut builder = Builder::new(scene, &mut cache.textures, &mut cache.prebaked);
    for &(cx, cz) in keys {
        let shown = scene.chunks[&(cx, cz)].displays.iter();
        for shown in shown.filter(|shown| !shown.is_beam()) {
            let corner = [shown.bounds.min_x, shown.bounds.min_z].map(|v| v.floor() as i32);
            if corner.map(floor_div16) == [cx, cz] {
                builder.display(shown, eye, radius);
            }
        }
        builder.settle(origin, into, images);
    }
}

#[cfg(feature = "gpu")]
impl<'a> Builder<'a> {
    fn new(
        world: &'a WorldScene,
        textures: &'a mut Textures,
        prebaked: &'a mut FxHashMap<usize, PrebakedModel>,
    ) -> Self {
        Self {
            world,
            lut: minecraft_lightmap(),
            textures,
            prebaked,
            faces: Vec::new(),
        }
    }

    /// Turns the faces found so far into triangles that count from `origin`.
    fn settle(
        &mut self,
        origin: [f64; 3],
        into: &mut crate::mesh::Mesh,
        images: &mut crate::mesh::Textures,
    ) {
        let scene = self.world;
        let mut lit = rustc_hash::FxHashSet::default();
        let mut polishes = FxHashMap::default();
        for face in self.faces.drain(..) {
            let image = &self.textures.list[face.tex as usize];
            let [x, y, z] = face.block;
            let block = scene.block_id_at(x, y, z);
            let def = &scene.defs[block as usize];
            let polish = *polishes
                .entry(block)
                .or_insert_with(|| crate::mesh::polished(crate::mesh::polish_of(&def.name)));
            let tint = scene
                .resolve_tint(face.tint_kind, def.tint_param, x, y, z)
                .unwrap_or_else(|| face.tint.map(|t| f32::from(t) / 255.));
            let level = if face.flags & ENTITY != 0 {
                0
            } else {
                def.light_level
            };
            let glows = level > 0 || face.flags & EMISSIVE != 0;
            let flags = [
                (glows, crate::mesh::GLOWS),
                (face.flags & TRANSLUCENT != 0, crate::mesh::GLASS),
                (face.tint_kind == TintKind::Water, crate::mesh::WATER),
                (
                    matches!(face.tint_kind, TintKind::Foliage | TintKind::Grass)
                        && image.has_transparent
                        || def.is_leaves,
                    crate::mesh::LEAF,
                ),
            ];
            let finish = crate::mesh::Finish {
                flags: flags
                    .iter()
                    .filter(|(on, _)| *on)
                    .map(|(_, bit)| bit)
                    .sum::<u32>()
                    | polish,
                tint: tint.map(|v| v.powf(2.2)),
                emission: f32::from(level.max(if glows { 8 } else { 0 })) / 15.,
                gloss: 0.,
            };
            if level > 0 && lit.insert(face.block) {
                let color = crate::mesh::glow_color(image);
                into.lamps.push(crate::mesh::Lamp {
                    center: std::array::from_fn(|i| {
                        (f64::from(face.block[i]) + 0.5 - origin[i]) as f32
                    }),
                    color: color.map(|c| c * (f32::from(level) / 15.).powi(2)),
                });
            }
            let mut corners = [[0f32; 3]; 4];
            let mut uvs = [[0f32; 2]; 4];
            let count = face.corners();
            for i in 0..count {
                let (place, uv) = face.corner(i);
                corners[i] = std::array::from_fn(|k| (f64::from(place[k]) - origin[k]) as f32);
                uvs[i] = uv;
            }
            let id = images.id(image);
            into.polygon(
                &corners[..count],
                &uvs[..count],
                face.normal(),
                (id, image),
                finish,
            );
        }
    }
}
