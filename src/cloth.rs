//! Loose parts of a Blockfield uniform: strands, scarf ends, a cape, an aerial. They bend as
//! `UniformCloth` of the game client bends them; the kit itself says how far each kind swings.

use rustc_hash::FxHashMap;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::bedrock::{BedrockQuad, bedrock_euler, bedrock_point_to_world};
use crate::math::Affine3x4;

const FLUTTER_SPEED: f64 = 11.0;
const BREEZE_SPEED: f64 = 1.9;

/// Radians by which the wave lags for every block away from the seam.
const WAVE: f64 = 9.0;

/// Which way loose cloth is pulled in one frame, in the axes of the scene.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wind {
    /// Unit vectors of the pull at the seam and at the free end; still air pulls straight down.
    pub near: [f64; 3],
    pub far: [f64; 3],
    /// From still air at 0 to a run at 1.
    pub strength: f64,
    /// Time for the waves in the cloth.
    pub seconds: f64,
}

/// How one kind of loose parts swings from the shape it is sewn in, in degrees and pixels.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sway {
    /// Swing away from the body, which cloth nears but never reaches, and along the body.
    pub lift: f64,
    pub side: f64,
    /// Swing of the free end in still air and on a run.
    pub breeze: f64,
    pub flutter: f64,
    /// Longest straight piece of the bent part.
    pub step: f64,
    /// Leans away from the way its owner moves instead of hanging.
    #[serde(default)]
    pub springy: bool,
    /// All parts of this kind wave together.
    #[serde(default)]
    pub whole: bool,
}

/// The seam of a loose cube and the axes it bends about, in the space of its quads.
#[derive(Debug, Clone)]
pub struct LooseCube {
    /// Place of the cube in the list of its bone.
    pub cube: u16,
    pub sway: Sway,
    seam: [f64; 3],
    across: [f64; 3],
    along: [f64; 3],
    outwards: [f64; 3],
}

impl LooseCube {
    pub(crate) fn parse(
        cube: &Map<String, Value>,
        index: u16,
        sways: &FxHashMap<String, Sway>,
    ) -> Result<Option<Self>, String> {
        let Some(name) = cube.get("sway") else {
            return Ok(None);
        };
        let sway = name
            .as_str()
            .and_then(|name| sways.get(name))
            .ok_or_else(|| format!("the geometry has no sway {name}"))?;
        let vector = |key: &str| {
            cube.get(key)
                .and_then(|value| <[f64; 3]>::deserialize(value).ok())
                .ok_or_else(|| format!("a loose cube needs a {key}"))
        };
        let [rx, ry, rz] = match cube.get("rotation") {
            Some(_) => vector("rotation")?,
            None => [0.0; 3],
        };
        let turn = bedrock_euler(rx, ry, rz);
        let axis = |x, y, z| turn.apply_dir(x, y, z).into();
        Ok(Some(Self {
            cube: index,
            sway: *sway,
            seam: bedrock_point_to_world(vector("pivot")?),
            across: axis(-1.0, 0.0, 0.0),
            along: axis(0.0, -1.0, 0.0),
            outwards: axis(0.0, 0.0, -1.0),
        }))
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn lerp(share: f64, from: f64, to: f64) -> f64 {
    from + (to - from) * share
}

fn wide(v: [f32; 3]) -> [f64; 3] {
    v.map(f64::from)
}

fn sideways(across: f64, along: f64, outwards: f64) -> f64 {
    across.atan2(along.hypot(outwards))
}

/// The pull of the wind in the space of one model part.
pub(crate) struct Pull {
    near: [f64; 3],
    far: [f64; 3],
    drift: [f64; 3],
    strength: f64,
    seconds: f64,
}

impl Wind {
    /// The pull in the space that `part` takes into the scene.
    pub(crate) fn inside(&self, part: &Affine3x4) -> Pull {
        let axis = |x, y, z| {
            let v: [f64; 3] = part.apply_dir(x, y, z).into();
            v.map(|value| value / dot(v, v).sqrt())
        };
        let axes = [
            axis(1.0, 0.0, 0.0),
            axis(0.0, 1.0, 0.0),
            axis(0.0, 0.0, 1.0),
        ];
        let turned = |v: [f64; 3]| axes.map(|axis| dot(axis, v));
        Pull {
            near: turned(self.near),
            far: turned(self.far),
            drift: turned(sub(self.near, [0.0, -1.0, 0.0])),
            strength: self.strength,
            seconds: self.seconds,
        }
    }
}

/// One corner from the seam: across the part, along it and out of it.
#[derive(Debug, Clone)]
struct Point {
    at: [f64; 3],
    uv: [f32; 2],
}

#[derive(Debug, Clone)]
struct Strip {
    corners: [Point; 4],
    normal: [f64; 3],
}

/// A loose cube cut across the way it bends, in blocks of its model part.
#[derive(Debug, Clone)]
pub(crate) struct Cloth {
    cube: u16,
    sway: Sway,
    seam: [f64; 3],
    axes: [[f64; 3]; 3],
    length: f64,
    spread: f64,
    phase: f64,
    strips: Vec<Strip>,
}

impl Cloth {
    /// Takes `loose` and its `quads` into the model part with `rest`; `pivot` is that of the bone.
    pub(crate) fn new(
        loose: &LooseCube,
        quads: &[BedrockQuad],
        pivot: [f64; 3],
        rest: &Affine3x4,
    ) -> Self {
        let into = |[x, y, z]: [f64; 3]| -> [f64; 3] { rest.apply_point(x, y, z).into() };
        let turn = |[x, y, z]: [f64; 3]| -> [f64; 3] { rest.apply_dir(x, y, z).into() };
        let seam = into(loose.seam);
        let from_pivot = sub(seam, into(pivot));
        let (mut across, mut along) = (turn(loose.across), turn(loose.along));
        let outwards = turn(loose.outwards);
        let corners: Vec<[[f64; 3]; 4]> = quads
            .iter()
            .map(|quad| quad.verts.map(|v| sub(into(wide(v)), seam)))
            .collect();
        let reach = corners
            .iter()
            .flatten()
            .map(|&corner| dot(corner, along))
            .fold(
                0.0f64,
                |far, at| if at.abs() > far.abs() { at } else { far },
            );
        if reach < 0.0 {
            along = along.map(|value| -value);
            across = across.map(|value| -value);
        }
        let axes = [across, along, outwards];
        let framed = |v: [f64; 3]| axes.map(|axis| dot(axis, v));
        let mut strips = Vec::new();
        for (quad, corners) in quads.iter().zip(&corners) {
            let normal = framed(turn(wide(quad.normal)));
            let point = |i: usize| Point {
                at: framed(corners[i]),
                uv: quad.uvs[i],
            };
            cut(std::array::from_fn(point), normal, loose.sway, &mut strips);
        }
        Self {
            cube: loose.cube,
            sway: loose.sway,
            seam,
            axes,
            length: reach.abs().max(1e-3),
            spread: sideways(across[1], along[1], outwards[1]),
            phase: if loose.sway.whole {
                0.0
            } else {
                dot(from_pivot, [5.0, 3.0, 7.0]) * 6.0
            },
            strips,
        }
    }

    /// Height of the seam in blocks below the pivot of its model part.
    pub(crate) fn seam_height(&self) -> f64 {
        self.seam[1]
    }

    /// The part as the pull bends it; `fold` turns what is sewn to a forearm around the elbow.
    pub(crate) fn hang<'a>(
        &'a self,
        pull: &Pull,
        fold: Option<&Affine3x4>,
    ) -> impl Iterator<Item = BedrockQuad> + 'a {
        let folded = |v: [f64; 3]| fold.map_or(v, |f| f.apply_dir(v[0], v[1], v[2]).into());
        let seam: [f64; 3] = fold.map_or(self.seam, |f| {
            f.apply_point(self.seam[0], self.seam[1], self.seam[2])
                .into()
        });
        let axes = self.axes.map(folded);
        let along = |v: [f64; 3]| axes.map(|axis| dot(axis, v));
        let Sway { lift, side, .. } = self.sway;
        let ends = |v: [f64; 3]| {
            let [x, y, z] = along(v);
            if self.sway.springy {
                return [z * lift.to_radians(), x * side.to_radians()];
            }
            [self.lift(y, z), self.side(x, y, z)]
        };
        let [near, far] = if self.sway.springy {
            [ends(pull.drift); 2]
        } else {
            [ends(pull.near), ends(pull.far)]
        };
        let flutter = lerp(pull.strength, self.sway.breeze, self.sway.flutter).to_radians();
        let (strength, seconds) = (pull.strength, pull.seconds);
        let bent = move |at: [f64; 3]| {
            let share = at[1] / self.length;
            let wave = self.phase - at[1] * WAVE;
            let swing = flutter
                * share
                * lerp(
                    strength,
                    (seconds * BREEZE_SPEED + wave).sin(),
                    (seconds * FLUTTER_SPEED + wave).sin(),
                );
            let lift = lerp(share, near[0], far[0]) + swing;
            let side = lerp(share, near[1], far[1]) + swing / 2.0;
            let lift = if self.sway.springy {
                lift
            } else {
                lift.max(0.0)
            };
            (lift, side)
        };
        self.strips.iter().map(move |strip| {
            let mut normal = [0.0; 3];
            let verts = strip.corners.each_ref().map(|corner| {
                let (lift, side) = bent(corner.at);
                normal = place(&axes, strip.normal, lift, side);
                let at = place(&axes, corner.at, lift, side);
                std::array::from_fn(|i| (seam[i] + at[i]) as f32)
            });
            BedrockQuad {
                verts,
                uvs: strip.corners.each_ref().map(|corner| corner.uv),
                normal: normal.map(|value| value as f32),
                double_sided: true,
                cube: self.cube,
            }
        })
    }

    /// The angle by which a pull lifts the cloth off the body.
    fn lift(&self, down: f64, off: f64) -> f64 {
        let angle = if off >= 0.0 {
            off.atan2(down)
        } else {
            std::f64::consts::PI * (-down).max(0.0) / down.hypot(off)
        };
        let most = self.sway.lift.to_radians();
        angle * most / (angle + most)
    }

    /// The angle by which a pull swings the cloth along the body.
    fn side(&self, across: f64, along: f64, outwards: f64) -> f64 {
        let most = self.sway.side.to_radians();
        (sideways(across, along, outwards) - self.spread).clamp(-most, most)
    }
}

/// Splits a long face across the way it bends.
fn cut(corners: [Point; 4], normal: [f64; 3], sway: Sway, out: &mut Vec<Strip>) {
    let [first, last, far, near] = corners.each_ref().map(|corner| corner.at[1]);
    let same = |a: f64, b: f64| (a - b).abs() < 1e-5;
    let steps = if same(first, near) && same(last, far) {
        ((last - first).abs() * 16.0 / sway.step).round().max(1.0) as usize
    } else {
        1
    };
    let between = |from: &Point, to: &Point, share: f64| Point {
        at: std::array::from_fn(|i| lerp(share, from.at[i], to.at[i])),
        uv: std::array::from_fn(|i| lerp(share, from.uv[i].into(), to.uv[i].into()) as f32),
    };
    let [a, b, c, d] = &corners;
    for i in 0..steps {
        let from = i as f64 / steps as f64;
        let to = (i + 1) as f64 / steps as f64;
        out.push(Strip {
            corners: [
                between(a, b, from),
                between(a, b, to),
                between(d, c, to),
                between(d, c, from),
            ],
            normal,
        });
    }
}

/// The seam keeps its place: cloth leans along the body like a parallelogram.
fn place(axes: &[[f64; 3]; 3], point: [f64; 3], lift: f64, side: f64) -> [f64; 3] {
    let across = point[0] + point[1] * side.sin();
    let along = point[1] * side.cos();
    let down = along * lift.cos() - point[2] * lift.sin();
    let off = along * lift.sin() + point[2] * lift.cos();
    std::array::from_fn(|i| axes[0][i] * across + axes[1][i] * down + axes[2][i] * off)
}
