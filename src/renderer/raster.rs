//! Cached block faces for interactive worker shots. Keep the ray path for
//! scenes whose geometry cannot be represented by this mesh.
use super::*;
use std::cell::Cell;
use std::sync::{Arc, Weak};

type Point = [f32; 3];

#[derive(Clone, Copy)]
enum Color {
    Lit(Point),
    // Compute terrain AO only once a texel passes clipping, depth and alpha tests.
    Pending {
        block: [i32; 3],
        normal: [i8; 3],
        shade: bool,
        tint: TintKind,
    },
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

struct Face {
    corners: [Point; 4],
    uv: [[f32; 2]; 4],
    normal: Point,
    color: Cell<Color>,
    tex: Arc<TexImage>,
    translucent: bool,
}

#[derive(Default)]
pub(crate) struct Cache {
    scene: Weak<WorldScene>,
    lighting: (Environment, bool),
    mesh: Option<Mesh>,
}

/// Terrain faces in section order, with each section's centre and end index so
/// frames can paint near sections first and skip shading what they hide.
struct Mesh {
    faces: Vec<Face>,
    sections: Vec<([f32; 3], usize)>,
}

const MAX_FACES: usize = 700_000;

struct Builder<'a> {
    world: &'a WorldScene,
    lut: &'a [[Rgb; 16]; 16],
    faces: Vec<Face>,
}

impl Builder<'_> {
    fn terrain(mut self) -> Option<Mesh> {
        let mut sections = Vec::new();
        for (&(cx, cz), chunk) in &self.world.chunks {
            for (&sy, sec) in &chunk.sections {
                if sec.blocks.is_none() && sec.uniform == 0 {
                    continue;
                }
                let centre = [cx, sy, cz].map(|v| (v * 16 + 8) as f32);
                for i in 0..4096 {
                    let id = sec.block_at(i & 15, i >> 8, (i >> 4) & 15);
                    if id == 0 {
                        continue;
                    }
                    let x = cx * 16 + (i & 15) as i32;
                    let y = sy * 16 + (i >> 8) as i32;
                    let z = cz * 16 + ((i >> 4) & 15) as i32;
                    if chunk.replaced_blocks.contains(&(x, y, z)) {
                        continue;
                    }
                    let def = &self.world.defs[id as usize];
                    if def.fluid.is_some() {
                        return None;
                    }
                    let model = def.model_at(x, y, z);
                    if model.is_none() && def.first_invisible {
                        continue;
                    }
                    // Inside a section all six neighbours are direct array reads.
                    let mut mask = if !def.cull_same_neighbor
                        && chunk.replaced_blocks.is_empty()
                        && model.is_some_and(|m| m.cullface_dirs == 63)
                        && [i & 15, i >> 8, (i >> 4) & 15]
                            .into_iter()
                            .all(|v| (1..15).contains(&v))
                    {
                        let mut bits = 0;
                        for (bit, j) in [i - 256, i + 256, i - 16, i + 16, i - 1, i + 1]
                            .into_iter()
                            .enumerate()
                        {
                            let neighbour = sec.block_at(j & 15, j >> 8, (j >> 4) & 15);
                            if neighbour != 0 && self.world.defs[neighbour as usize].opaque {
                                bits |= 1 << (bit + 6);
                            }
                        }
                        bits
                    } else {
                        block_cull_mask(self.world, def, model, x, y, z, id)
                    };
                    // Cull interior leaf faces so a forest fits the mesh budget.
                    if crate::assets::is_leaves_name(&def.name) {
                        mask |= compute_cull_mask(self.world, x, y, z, id, false) as u16;
                    }
                    if mask & 63 == 63 || mask >> 6 == 63 {
                        continue;
                    }
                    self.model(
                        model?,
                        Affine3x4::translation(x as f64, y as f64, z as f64),
                        [x, y, z],
                        mask,
                        None,
                    )?;
                }
                sections.push((centre, self.faces.len()));
            }
        }
        // The kept mesh is the worker's largest allocation; drop doubling slack.
        self.faces.shrink_to_fit();
        Some(Mesh {
            faces: self.faces,
            sections,
        })
    }

    fn display(&mut self, de: &DisplayEntity, cam: Camera, distance: f64) -> Option<()> {
        if !in_view_range(de, cam.x, cam.y, cam.z, distance) {
            return Some(());
        }
        let inv = billboard_matrices(de, (cam.yaw, cam.pitch)).map_or(de.inv_mat, |m| m.0);
        self.model(
            de.model.as_ref()?,
            inv.invert()?,
            de.anchor.map(|v| v.floor() as i32),
            0,
            Some(de),
        )
    }

    fn model(
        &mut self,
        model: &BakedModel,
        transform: Affine3x4,
        [x, y, z]: [i32; 3],
        mask: u16,
        entity: Option<&DisplayEntity>,
    ) -> Option<()> {
        if !model.tris.is_empty() {
            return None;
        }
        for el in &model.elements {
            let pose = if el.has_rot {
                transform.mul(&el.inv_mat.invert()?)
            } else {
                transform
            };
            let normals = Affine3x4::normal_matrix_from_inverse(&pose.invert()?);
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
                if self.faces.len() >= MAX_FACES {
                    return None;
                }
                let axis = [1, 2, 0][fi / 2];
                let mut n = [0.; 3];
                n[axis] = if fi % 2 == 0 { -1. } else { 1. };
                let (nx, ny, nz) = normals.apply_normal(n[0], n[1], n[2]);
                let (in_x, in_y, in_z) = dominant_axis_normal(nx, ny, nz);
                let mut uv = [[0.; 2]; 4];
                let corners = std::array::from_fn(|i| {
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
                let color = if model.full_opaque
                    && entity.is_none()
                    && !f.emissive
                    && (f.tint_kind.is_dynamic() || f.tint == [1.; 3])
                {
                    Color::Pending {
                        block: [x, y, z],
                        normal: [in_x as i8, in_y as i8, in_z as i8],
                        shade: f.shade,
                        tint: f.tint_kind,
                    }
                } else {
                    let hit = ModelHit {
                        nx,
                        ny,
                        nz,
                        entity_light: entity.is_some() && f.shade,
                        emissive: f.emissive,
                        ..face_hit([in_x, in_y, in_z], f.shade, f.tint_kind)
                    };
                    let center = |j: usize| f64::from(corners[0][j] + corners[2][j]) * 0.5;
                    let lit = shade_hit(
                        self.world,
                        self.lut,
                        x,
                        y,
                        z,
                        &hit,
                        model.full_opaque && entity.is_none(),
                        entity.and_then(|e| e.brightness_override),
                        entity.map(|e| e.anchor),
                        center(0),
                        center(1),
                        center(2),
                        Rgb::default(),
                    );
                    let mut color = [lit.r, lit.g, lit.b];
                    for (i, c) in color.iter_mut().enumerate() {
                        if !f.tint_kind.is_dynamic() {
                            *c *= f.tint[i];
                        }
                        if let Some((idx, tint)) = entity.and_then(|e| e.item_tint)
                            && f.tint_index == Some(idx)
                        {
                            *c *= tint[i] as f32 / 255.;
                        }
                    }
                    Color::Lit(color)
                };
                self.faces.push(Face {
                    corners,
                    uv,
                    normal: [nx as f32, ny as f32, nz as f32],
                    color: Cell::new(color),
                    tex: tex.clone(),
                    translucent: f.translucent,
                });
            }
        }
        Some(())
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
}
impl Vertex {
    fn mix(self, b: Self, t: f32) -> Self {
        Self {
            x: self.x + (b.x - self.x) * t,
            y: self.y + (b.y - self.y) * t,
            z: self.z + (b.z - self.z) * t,
            u: self.u + (b.u - self.u) * t,
            v: self.v + (b.v - self.v) * t,
        }
    }
}

struct Frame<'a> {
    world: &'a WorldScene,
    lut: &'a [[Rgb; 16]; 16],
    basis: CameraBasisEcho,
    sky: &'a SkyCtx<'a>,
    pixels: Vec<Rgb>,
    depth: Vec<f32>,
}

impl Frame<'_> {
    fn color(&self, face: &Face) -> Point {
        match face.color.get() {
            Color::Lit(color) => color,
            Color::Pending {
                block: [x, y, z],
                normal: [nx, ny, nz],
                shade,
                tint,
            } => {
                let hit = face_hit([nx.into(), ny.into(), nz.into()], shade, tint);
                let lit = shade_hit(
                    self.world,
                    self.lut,
                    x,
                    y,
                    z,
                    &hit,
                    true,
                    None,
                    None,
                    0.,
                    0.,
                    0.,
                    Rgb::default(),
                );
                let c = [lit.r, lit.g, lit.b];
                face.color.set(Color::Lit(c));
                c
            }
        }
    }

    fn draw(&mut self, groups: &[&[Face]], overlay: bool, cb: &CamBasis) {
        let mut alpha = Vec::new();
        for face in groups.iter().flat_map(|g| g.iter()) {
            let v = face.corners[0];
            let eye = self.basis.eye;
            let diff = |i: usize| eye[i] as f32 - v[i];
            if diff(0) * face.normal[0] + diff(1) * face.normal[1] + diff(2) * face.normal[2] <= 0.
            {
                continue;
            }
            if face.translucent || overlay {
                alpha.push((
                    diff(0) * diff(0) + diff(1) * diff(1) + diff(2) * diff(2),
                    face,
                ));
            } else {
                self.paint(face, false);
            }
        }
        if !overlay {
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
        }
        alpha.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, face) in alpha {
            self.paint(face, overlay);
        }
    }

    fn paint(&mut self, f: &Face, overlay: bool) {
        let b = &self.basis;
        let mut points = [Vertex::default(); 7];
        let mut len = 0;
        let view = |i: usize| {
            let p = f.corners[i];
            let dot = |a: [f64; 3]| {
                (p[0] as f64 - b.eye[0]) * a[0]
                    + (p[1] as f64 - b.eye[1]) * a[1]
                    + (p[2] as f64 - b.eye[2]) * a[2]
            };
            Vertex {
                x: (dot(b.right) / b.half_w) as f32,
                y: (-dot(b.up) / b.half_h) as f32,
                z: dot(b.forward) as f32,
                u: f.uv[i][0],
                v: f.uv[i][1],
            }
        };
        let mut prev = view(3);
        const NEAR: f32 = 0.05;
        for i in 0..4 {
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
        let mut outside = 3;
        for p in &mut points[..len] {
            p.z = 1. / p.z;
            p.x = (1. + p.x * p.z) * (w as f32 * 0.5);
            p.y = (1. + p.y * p.z) * (h as f32 * 0.5);
            p.u *= p.z;
            p.v *= p.z;
            if p.x > 0. {
                outside &= !1;
            }
            if p.x < w as f32 {
                outside &= !2;
            }
            min_y = min_y.min((p.y - 0.5).ceil() as usize);
            max_y = max_y.max((p.y - 0.5).ceil() as usize);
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
        let (tw, th) = (f.tex.w as f32, f.tex.h as f32);
        let (zx, zy) = grad(|p| p.z);
        let (gux, guy) = grad(|p| p.u);
        let (gvx, gvy) = grad(|p| p.v);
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
            };
            for x in (left.x - 0.5).ceil() as usize..w.min((right.x - 0.5).ceil() as usize) {
                let idx = y * w + x;
                let dx = x as f32 + 0.5 - o.x;
                let p = Vertex {
                    z: row.z + zx * dx,
                    u: row.u + gux * dx,
                    v: row.v + gvx * dx,
                    ..row
                };
                // Coplanar faces of one model tie up to rounding; the later one
                // wins, as under the client's LEQUAL test, instead of speckling.
                if !overlay && p.z < self.depth[idx] * (1. - 1e-5) {
                    continue;
                }
                let d = 1. / p.z;
                let level = if fixed {
                    level
                } else {
                    TexImage::mip_level(footprint(&p))
                };
                let tex = f.tex.sample_level(p.u * d, p.v * d, level);
                if tex.a == 0 || (!f.translucent && tex.a <= 12) {
                    continue;
                }
                let color = self.color(f);
                let c = Rgb::new(
                    color[0] * tex.r as f32 / 255.,
                    color[1] * tex.g as f32 / 255.,
                    color[2] * tex.b as f32 / 255.,
                );
                let c = apply_fog(c, self.sky.sky.horizon, d as f64);
                if f.translucent && tex.a < 255 {
                    self.pixels[idx] = self.pixels[idx].lerp(c, tex.a as f32 / 255.);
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
        let sky = SkyCtx {
            distance,
            clouds: assets.and_then(|a| a.clouds.as_ref()),
            sky: env.sky(),
        };
        let lut = if cam.night_vision {
            minecraft_night_vision_lightmap()
        } else {
            &build_lightmap(&sky.sky)
        };
        let builder = || Builder {
            world: scene,
            lut,
            faces: Vec::new(),
        };
        if self.scene.as_ptr() != Arc::as_ptr(scene) || self.lighting != (env, cam.night_vision) {
            self.scene = Arc::downgrade(scene);
            self.lighting = (env, cam.night_vision);
            self.mesh = None;
            self.mesh = builder().terrain();
        }
        let mesh = self.mesh.as_ref()?;
        // Near sections first: the depth test then rejects hidden faces before shading.
        let mut order: Vec<_> = (0..mesh.sections.len()).collect();
        let eye = [cam.x, cam.y, cam.z].map(|v| v as f32);
        let dist = |i: usize| {
            let c = mesh.sections[i].0;
            (0..3).map(|k| (c[k] - eye[k]).powi(2)).sum::<f32>()
        };
        order.sort_by_cached_key(|&i| dist(i).to_bits());
        let mut groups: Vec<&[Face]> = order
            .iter()
            .map(|&i| {
                let start = i.checked_sub(1).map_or(0, |j| mesh.sections[j].1);
                &mesh.faces[start..mesh.sections[i].1]
            })
            .collect();
        let mut entities = builder();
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
        let mut overlays = builder();
        for de in &scene.overlays {
            overlays.display(de, cam, distance)?;
        }
        groups.push(&entities.faces);
        let draw = |cam: Camera| {
            let (w, h) = (cam.width as usize, cam.height as usize);
            let cb = CamBasis::from_camera(cam);
            let mut frame = Frame {
                world: scene,
                lut,
                basis: cb.echo(cam),
                sky: &sky,
                pixels: vec![Rgb::default(); w * h],
                depth: vec![0.; w * h],
            };
            frame.draw(&groups, false, &cb);
            frame.draw(&[&overlays.faces], true, &cb);
            frame.pixels
        };
        let (w, h) = (cam.width as usize, cam.height as usize);
        let pixels = if panorama {
            panorama_pixels(cam, draw)
        } else {
            draw(cam)
        };
        let mut buf = Vec::with_capacity(w * h * 3);
        for c in pixels {
            buf.extend_from_slice(&[to_u8(c.r), to_u8(c.g), to_u8(c.b)]);
        }
        Some(buf)
    }
}

// Keep one display orientation and one mesh across all six faces. A one-pixel
// guard band lets bilinear samples straddle cube edges without clamping to them.
fn panorama_pixels(cam: Camera, draw: impl Fn(Camera) -> Vec<Rgb>) -> Vec<Rgb> {
    let w = cam.width as usize;
    let h = cam.height as usize;
    let n = w / 4 + 2;
    let fov = 2. * (n as f64 / (n - 2) as f64).atan().to_degrees();
    let faces = [
        (0., 0.),
        (90., 0.),
        (180., 0.),
        (-90., 0.),
        (0., -90.),
        (0., 90.),
    ]
    .map(|(yaw, pitch)| {
        let face = Camera {
            yaw: cam.yaw + yaw,
            pitch,
            fov,
            width: n as u32,
            height: n as u32,
            ..cam
        };
        draw(face)
    });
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
