//! Blockfield Decor static track curves (`blockfield:track_curves` chunk attachment, T-524).
//!
//! The decor mod keeps Create-shaped track curves as plain data in each chunk the curve
//! touches and bends its straight wide-gauge track model (`shape=xo`) along the curve in
//! the chunk mesh. This module reads the same data and bends the same baked model into a
//! triangle soup, one display per model piece, so previews match the game client.
//!
//! The curve shape is Create 6's `BezierConnection` (MIT, (c) simibubi), as ported in
//! `blockfield-decor`'s `TrackCurve`.

use std::collections::BTreeMap;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::assets::{
    AssetPack, BakedModel, BakedTri, FACE_DOWN, FACE_EAST, FACE_NORTH, FACE_SOUTH, FACE_UP,
    FACE_WEST, Texel,
};
use crate::math::{Aabb, Affine3x4};
use crate::nbt::NbtValue;

pub const ATTACHMENT: &str = "blockfield:track_curves";

const LENGTH_SCAN: usize = 16;
const ARC_SAMPLES_PER_BLOCK: f64 = 8.0;

type V3 = [f64; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn norm(a: V3) -> V3 {
    let l = len(a);
    if l < 1e-12 { a } else { scale(a, 1.0 / l) }
}
fn lerp(t: f64, a: V3, b: V3) -> V3 {
    add(a, scale(sub(b, a), t))
}

/// One static curve with its Create-derived geometry.
#[derive(Debug, Clone)]
pub struct TrackCurve {
    pub start1: V3,
    pub start2: V3,
    pub axis1: V3,
    pub axis2: V3,
    pub normal1: V3,
    pub normal2: V3,
    /// Block id of the straight track whose `shape=xo` model is bent along the curve.
    pub track: String,
    finish1: V3,
    finish2: V3,
    pub length: f64,
    arc_t: Vec<f64>,
}

impl TrackCurve {
    pub fn new(
        start1: V3,
        start2: V3,
        axis1: V3,
        axis2: V3,
        normal1: V3,
        normal2: V3,
        track: String,
    ) -> Self {
        let axis1 = norm(axis1);
        let axis2 = norm(axis2);
        let handle = determine_handles(start1, start2, axis1, axis2);
        let mut c = Self {
            start1,
            start2,
            axis1,
            axis2,
            normal1: norm(normal1),
            normal2: norm(normal2),
            track,
            finish1: add(start1, scale(axis1, handle)),
            finish2: add(start2, scale(axis2, handle)),
            length: 0.0,
            arc_t: Vec::new(),
        };
        let mut length = 0.0;
        let mut previous = start1;
        for i in 1..=LENGTH_SCAN {
            let p = c.position(i as f64 / LENGTH_SCAN as f64);
            length += len(sub(p, previous));
            previous = p;
        }
        c.length = length;
        let samples = ((length * ARC_SAMPLES_PER_BLOCK).ceil() as usize + 1).max(2);
        let mut ts = vec![0.0; samples];
        let mut dist = vec![0.0; samples];
        previous = start1;
        for i in 1..samples {
            let t = i as f64 / (samples - 1) as f64;
            let p = c.position(t);
            ts[i] = t;
            dist[i] = dist[i - 1] + len(sub(p, previous));
            previous = p;
        }
        let total = dist[samples - 1];
        let mut arc_t = vec![0.0; samples];
        let mut j = 0;
        for (i, slot) in arc_t.iter_mut().enumerate() {
            let target = total * i as f64 / (samples - 1) as f64;
            while j < samples - 2 && dist[j + 1] < target {
                j += 1;
            }
            let span = dist[j + 1] - dist[j];
            let f = if span <= 0.0 {
                0.0
            } else {
                ((target - dist[j]) / span).clamp(0.0, 1.0)
            };
            *slot = ts[j] + (ts[j + 1] - ts[j]) * f;
        }
        c.arc_t = arc_t;
        c
    }

    /// Stable identity across the chunks that each hold a copy.
    pub fn key(&self) -> String {
        format!(
            "{:?}{:?}{:?}{:?}{}",
            self.start1, self.start2, self.axis1, self.axis2, self.track
        )
    }

    pub fn position(&self, t: f64) -> V3 {
        let v1 = lerp(t, self.start1, self.finish1);
        let v2 = lerp(t, self.finish1, self.finish2);
        let v3 = lerp(t, self.finish2, self.start2);
        lerp(t, lerp(t, v1, v2), lerp(t, v2, v3))
    }

    pub fn tangent(&self, t: f64) -> V3 {
        let d = add(
            add(
                scale(self.start1, -3.0 * t * t + 6.0 * t - 3.0),
                scale(self.finish1, 9.0 * t * t - 12.0 * t + 3.0),
            ),
            add(
                scale(self.finish2, -9.0 * t * t + 6.0 * t),
                scale(self.start2, 3.0 * t * t),
            ),
        );
        norm(d)
    }

    fn face_normal(&self, t: f64) -> V3 {
        if self.normal1 == self.normal2 {
            return self.normal1;
        }
        let theta = dot(self.normal1, self.normal2).clamp(-1.0, 1.0).acos();
        let s = theta.sin();
        if s < 1e-6 {
            return self.normal1;
        }
        add(
            scale(self.normal1, ((1.0 - t) * theta).sin() / s),
            scale(self.normal2, (t * theta).sin() / s),
        )
    }

    /// (tangent, up, lateral = tangent x up): the frame the straight model is bent into.
    pub fn frame(&self, t: f64) -> (V3, V3, V3) {
        let tangent = self.tangent(t);
        let side = norm(cross(self.face_normal(t), tangent));
        let up = cross(tangent, side);
        let lateral = norm(cross(tangent, up));
        (tangent, up, lateral)
    }

    pub fn t_at_distance(&self, s: f64) -> f64 {
        if self.length <= 0.0 {
            return 0.0;
        }
        let f = (s / self.length).clamp(0.0, 1.0) * (self.arc_t.len() - 1) as f64;
        let i = (f as usize).min(self.arc_t.len() - 2);
        self.arc_t[i] + (self.arc_t[i + 1] - self.arc_t[i]) * (f - i as f64)
    }

    /// Model pieces along the curve, as `TrackFootprint.pieces` in the decor mod.
    pub fn pieces(&self) -> usize {
        (self.length.round() as usize).max(1)
    }

    /// Bends a block-space model point of piece `index` onto the curve (world space).
    pub fn bend(&self, index: usize, p: V3) -> V3 {
        let piece = self.length / self.pieces() as f64;
        let t = self.t_at_distance(index as f64 * piece + p[0] * piece);
        let (_, up, lateral) = self.frame(t);
        add(
            add(self.position(t), scale(up, p[1])),
            scale(lateral, p[2] - 0.5),
        )
    }
}

/// `BezierConnection.determineHandles`: Bezier handle length.
fn determine_handles(end1: V3, end2: V3, axis1: V3, axis2: V3) -> f64 {
    let up = [0.0, 1.0, 0.0];
    let cross1 = cross(axis1, up);
    let cross2 = cross(axis2, up);
    let a1 = (-axis2[2]).atan2(-axis2[0]);
    let a2 = axis1[2].atan2(axis1[0]);
    let circle = 2.0 * std::f32::consts::PI as f64;
    let mut angle = ((a1 - a2) + circle) % circle;
    if (circle - angle).abs() < angle.abs() {
        angle = circle - angle;
    }
    let equal = |a: f64, b: f64| (b - a).abs() < 1.0e-5;
    let chord = len(sub(end2, end1)) / 3.0;
    if equal(angle, 0.0) {
        if let Some([t, u]) = intersect_y(end1, end2, axis1, cross2) {
            let (t, u) = (t.abs(), u.abs());
            let (min, max) = (t.min(u), t.max(u));
            if min > 1.2 && max / min > 1.0 && max / min < 3.0 {
                return max - min;
            }
        }
        return chord;
    }
    let n = circle / angle;
    let factor = 4.0 / 3.0 * (std::f64::consts::PI / (2.0 * n)).tan();
    match intersect_y(end1, end2, cross1, cross2) {
        None => chord,
        Some([_, u]) => {
            let handle = u.abs() * factor;
            if equal(handle, 0.0) { 1.0 } else { handle }
        }
    }
}

fn intersect_y(p1: V3, p2: V3, r: V3, s: V3) -> Option<[f64; 2]> {
    let q = sub(p2, p1);
    let rcs = r[0] * s[2] - r[2] * s[0];
    if (rcs).abs() < 1.0e-5 {
        return None;
    }
    let t = (q[0] * s[2] - q[2] * s[0]) / rcs;
    let u = (q[0] * r[2] - q[2] * r[0]) / rcs;
    Some([t, u])
}

fn vec3(value: Option<&NbtValue>) -> Option<V3> {
    let list = value?.as_list()?;
    if list.len() != 3 {
        return None;
    }
    let v = [list[0].as_f64()?, list[1].as_f64()?, list[2].as_f64()?];
    v.iter().all(|c| c.is_finite()).then_some(v)
}

/// Curves of one chunk from its root NBT (`fabric:attachments`).
pub fn parse_chunk(root: &FxHashMap<String, NbtValue>) -> Vec<TrackCurve> {
    let Some(list) = root
        .get("fabric:attachments")
        .and_then(NbtValue::as_compound)
        .and_then(|a| a.get(ATTACHMENT))
        .and_then(NbtValue::as_list)
    else {
        return Vec::new();
    };
    let up = [0.0, 1.0, 0.0];
    list.iter()
        .filter_map(|entry| {
            let c = entry.as_compound()?;
            let curve = TrackCurve::new(
                vec3(c.get("start1"))?,
                vec3(c.get("start2"))?,
                vec3(c.get("axis1"))?,
                vec3(c.get("axis2"))?,
                vec3(c.get("normal1")).unwrap_or(up),
                vec3(c.get("normal2")).unwrap_or(up),
                c.get("track")?.as_str()?.to_owned(),
            );
            // A curve longer than a map is corrupt data, not track.
            (curve.length.is_finite() && curve.length > 0.0 && curve.length < 512.0)
                .then_some(curve)
        })
        .collect()
}

/// The straight model (`shape=xo`) a curve bends.
pub fn straight_model(assets: &AssetPack, track: &str) -> Option<Arc<BakedModel>> {
    let mut props = BTreeMap::new();
    props.insert("shape".to_owned(), "xo".to_owned());
    let key = crate::world::canonical_block_key(track, &props);
    assets.resolve_model(track, &props, &key)
}

/// One bent piece of the straight model as a world-space triangle soup.
/// Vertices are relative to `origin` (the display anchor).
pub fn bend_piece(curve: &TrackCurve, model: &BakedModel, index: usize, origin: V3) -> BakedModel {
    let mut tris = Vec::new();
    for e in &model.elements {
        let to_block = if e.has_rot {
            e.inv_mat.invert().unwrap_or(Affine3x4::IDENTITY)
        } else {
            Affine3x4::IDENTITY
        };
        let b = e.box_aabb;
        let (x0, y0, z0, x1, y1, z1) = (b.min_x, b.min_y, b.min_z, b.max_x, b.max_y, b.max_z);
        for (fi, face) in e.faces.iter().enumerate() {
            if !face.present {
                continue;
            }
            let corners: [V3; 4] = match fi {
                FACE_DOWN => [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
                FACE_UP => [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
                FACE_NORTH => [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]],
                FACE_SOUTH => [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                FACE_WEST => [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
                FACE_EAST => [[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]],
                _ => continue,
            };
            let outward: V3 = match fi {
                FACE_DOWN => [0.0, -1.0, 0.0],
                FACE_UP => [0.0, 1.0, 0.0],
                FACE_NORTH => [0.0, 0.0, -1.0],
                FACE_SOUTH => [0.0, 0.0, 1.0],
                FACE_WEST => [-1.0, 0.0, 0.0],
                _ => [1.0, 0.0, 0.0],
            };
            // The face's outward direction after the bend, to orient the triangle normals.
            let centre = scale(corners.iter().fold([0.0; 3], |a, c| add(a, *c)), 0.25);
            let bent_out = {
                let tip = add(centre, scale(outward, 1.0 / 64.0));
                let (cx, cy, cz) = to_block.apply_point(centre[0], centre[1], centre[2]);
                let (tx, ty, tz) = to_block.apply_point(tip[0], tip[1], tip[2]);
                sub(
                    curve.bend(index, [tx, ty, tz]),
                    curve.bend(index, [cx, cy, cz]),
                )
            };
            let uv = corners.map(|c| face.uv_at(fi, c[0], c[1], c[2], &b));
            let world = corners.map(|c| {
                let (bx, by, bz) = to_block.apply_point(c[0], c[1], c[2]);
                sub(curve.bend(index, [bx, by, bz]), origin)
            });
            for (a, b2, c) in [(0usize, 1usize, 2usize), (0, 2, 3)] {
                let mut n = norm(cross(sub(world[b2], world[a]), sub(world[c], world[a])));
                if !n.iter().all(|v| v.is_finite()) || len(n) < 0.5 {
                    continue;
                }
                if dot(n, bent_out) < 0.0 {
                    n = scale(n, -1.0);
                }
                tris.push(BakedTri {
                    v0: world[a],
                    v1: world[b2],
                    v2: world[c],
                    uv0: uv[a],
                    uv1: uv[b2],
                    uv2: uv[c],
                    n,
                    tex: face.tex.clone(),
                    tint: face.tint,
                    shade: face.shade,
                    translucent: face.translucent,
                    emissive: face.emissive,
                });
            }
        }
    }
    BakedModel {
        elements: Vec::new(),
        tris,
        invisible: false,
        full_opaque: false,
        occludes: false,
        is_full_cube: false,
        transparent: true,
        is_water: false,
        cull_same_neighbor: false,
        cullface_dirs: 0,
        fusion_unresolved: false,
        light_level: 0,
    }
}

/// Anchor of a piece's display: its midpoint, lifted half a block. A display is lit by
/// the single light value at its anchor, and the cell just over the rails is open air;
/// the piece's own cell may be the grass block a ramp dips into, which stores no light.
pub fn piece_anchor(curve: &TrackCurve, index: usize) -> V3 {
    curve.bend(index, [0.5, 0.5, 0.5])
}

/// Grey of the track sleepers, for a model that failed to resolve.
pub const FALLBACK: Texel = Texel {
    r: 120,
    g: 120,
    b: 124,
    a: 255,
};

#[allow(dead_code)]
pub fn bounds_hint(curve: &TrackCurve) -> Aabb {
    let (mut lo, mut hi) = (curve.start1, curve.start1);
    for i in 0..=16 {
        let p = curve.position(i as f64 / 16.0);
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    Aabb::new(
        lo[0] - 2.5,
        lo[1] - 2.5,
        lo[2] - 2.5,
        hi[0] + 2.5,
        hi[1] + 2.5,
        hi[2] + 2.5,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(s1: V3, s2: V3, a1: V3, a2: V3) -> TrackCurve {
        let up = [0.0, 1.0, 0.0];
        TrackCurve::new(
            s1,
            s2,
            a1,
            a2,
            up,
            up,
            "blockfield:track_create_andesite_wide".into(),
        )
    }

    #[test]
    fn quarter_turn_matches_create() {
        let r = 8.0;
        let c = curve([0.0; 3], [r, 0.0, r], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]);
        for i in 0..=10 {
            let p = c.position(i as f64 / 10.0);
            let d = len(sub(p, [0.0, 0.0, r]));
            assert!((d - r).abs() < r * 0.003, "off circle at {i}: {d}");
        }
        assert!((c.length - std::f64::consts::PI * r / 2.0).abs() < 0.05);
        let (t0, up, lat) = c.frame(0.0);
        assert!(len(sub(t0, [1.0, 0.0, 0.0])) < 1e-6);
        assert!(len(sub(up, [0.0, 1.0, 0.0])) < 1e-9);
        assert!(len(sub(lat, [0.0, 0.0, 1.0])) < 1e-6, "lateral {lat:?}");
    }

    #[test]
    fn straight_curve_bends_to_identity() {
        let c = curve(
            [0.0, 64.0, 0.5],
            [4.0, 64.0, 0.5],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        );
        assert_eq!(c.pieces(), 4);
        let p = c.bend(1, [0.5, 0.25, 0.75]);
        assert!(len(sub(p, [1.5, 64.25, 0.75])) < 1e-6, "{p:?}");
    }

    #[test]
    fn parses_the_decor_codec() {
        let mut c = FxHashMap::default();
        let v = |x: f64, y: f64, z: f64| {
            NbtValue::List(vec![
                NbtValue::Double(x),
                NbtValue::Double(y),
                NbtValue::Double(z),
            ])
        };
        c.insert("start1".into(), v(0.0, 64.0, 0.5));
        c.insert("start2".into(), v(4.0, 65.0, 0.5));
        c.insert("axis1".into(), v(1.0, 0.0, 0.0));
        c.insert("axis2".into(), v(-1.0, 0.0, 0.0));
        c.insert(
            "track".into(),
            NbtValue::String("blockfield:track_create_andesite_wide".into()),
        );
        let mut att = FxHashMap::default();
        att.insert(
            ATTACHMENT.to_owned(),
            NbtValue::List(vec![NbtValue::Compound(c)]),
        );
        let mut root = FxHashMap::default();
        root.insert("fabric:attachments".to_owned(), NbtValue::Compound(att));
        let curves = parse_chunk(&root);
        assert_eq!(curves.len(), 1);
        assert!(curves[0].length > 4.0);
    }
}
