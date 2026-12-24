//! Finds places of a model that flicker in the game while the camera moves (`check-flicker`).

use std::path::Path;

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Serialize;

use crate::depth::{DepthMode, GameDepth, Painter};
use crate::person::{Held, HeldModel, People, Person, Posed};
use crate::preview::{
    BgMode, FrameScratch, MeshRenderer, StudioCam, StudioLights, compose_contact_sheet_rgb,
    write_image_output,
};

/// How a player looks at a model: blocks to its nearest point and the zoom of the sight.
const LOOKS: [(f64, f64); 6] = [
    (4.0, 1.0),
    (20.0, 1.0),
    (40.0, 1.0),
    (80.0, 1.0),
    (40.0, 8.0),
    (80.0, 8.0),
];
const TURNS: [f64; 4] = [0.0, 90.0, 180.0, 270.0];
const VIEW: [f64; 2] = [17.0, 6.0];
const HALF_FIELD_OF_VIEW: f64 = 35.0;
const HALF_SCREEN: f64 = 540.0;
const STEPS: usize = 16;
const STEP: f64 = 0.013;
const VISIBLE: u8 = 24;
const LISTED_PAIRS: usize = 8;
const TILE: u32 = 320;
const MARK: [u8; 3] = [255, 40, 40];

/// The worst side of one model at one distance and zoom.
#[derive(Debug, Clone, Serialize)]
pub struct LookFlicker {
    pub label: String,
    pub frame: usize,
    pub distance: f64,
    pub zoom: f64,
    pub yaw: f64,
    /// Pixels of a 1080p screen that change between two surfaces at one step of the camera.
    pub flicker: f64,
    /// The same as a share of the pixels of the model.
    pub share: f64,
    /// Pixels an outline inside the model jumps over at one step; they do not count as flicker.
    pub edges: f64,
    /// What shows through what, the most flickering first.
    pub pairs: Vec<PairFlicker>,
    #[serde(skip)]
    marks: Marks,
}

/// Two cubes that fight for the same pixels, each as `bone#place in the bone`.
#[derive(Debug, Clone, Serialize)]
pub struct PairFlicker {
    pub shown: String,
    pub hidden: String,
    pub flicker: f64,
}

/// Result of `check-flicker`.
#[derive(Debug, Serialize)]
pub struct FlickerReport {
    /// The largest `flicker` of all looks without a sight.
    pub eye: f64,
    /// The largest `flicker` of all looks through a sight.
    pub scope: f64,
    pub looks: Vec<LookFlicker>,
}

#[derive(Debug, Clone, Default)]
struct Marks {
    size: [u32; 2],
    pixels: Vec<[u8; 3]>,
}

impl Marks {
    /// Enlarges or shrinks the picture to the middle of a square tile.
    fn tile(&self) -> Vec<u8> {
        let [width, height] = self.size;
        let largest = width.max(height);
        let margin = [width, height].map(|side| (largest - side) / 2);
        let at = |tile: u32, side: usize| {
            (tile * largest / TILE)
                .checked_sub(margin[side])
                .filter(|&pixel| pixel < self.size[side])
        };
        (0..TILE * TILE)
            .flat_map(|i| match (at(i % TILE, 0), at(i / TILE, 1)) {
                (Some(x), Some(y)) => self.pixels[(y * width + x) as usize],
                _ => [24, 28, 36],
            })
            .collect()
    }
}

impl FlickerReport {
    fn new(looks: Vec<LookFlicker>) -> Self {
        let worst = |sighted: bool| {
            let seen = looks.iter().filter(|look| (look.zoom > 1.0) == sighted);
            seen.map(|look| look.flicker).fold(0.0, f64::max)
        };
        Self {
            eye: worst(false),
            scope: worst(true),
            looks,
        }
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!(self)
    }

    /// Draws every look in grey with its flickering pixels in red.
    pub fn write_marks(&self, out: &Path) -> Result<(), String> {
        let labels: Vec<String> = self
            .looks
            .iter()
            .map(|look| {
                let sight = if look.zoom > 1.0 { " 8X" } else { "" };
                format!(
                    "{} {}{sight}: {:.1}",
                    look.label, look.distance, look.flicker
                )
            })
            .collect();
        let tiles: Vec<(&str, Vec<u8>)> = labels
            .iter()
            .zip(&self.looks)
            .map(|(label, look)| (label.trim_start(), look.marks.tile()))
            .collect();
        let columns = LOOKS.len() as u32;
        let (width, height, sheet) =
            compose_contact_sheet_rgb(&tiles, TILE, TILE, columns, [48, 56, 70]);
        write_image_output(out, width, height, &sheet, false).map(|_| ())
    }
}

/// Something a check looks at from all sides.
trait Subject: Sync {
    fn label(&self) -> String;
    fn frame(&self) -> usize;
    fn corners(&self) -> Vec<[f64; 3]>;
    fn draw(&self, cam: &StudioCam, scratch: &mut FrameScratch);
    fn pieces(&self) -> Vec<String>;
}

struct PosedPerson<'a> {
    person: &'a Person,
    frame: usize,
    pose: &'a Posed,
}

impl Subject for PosedPerson<'_> {
    fn label(&self) -> String {
        self.person.label.clone()
    }

    fn frame(&self) -> usize {
        self.frame
    }

    fn corners(&self) -> Vec<[f64; 3]> {
        self.person.corners(self.pose)
    }

    fn draw(&self, cam: &StudioCam, scratch: &mut FrameScratch) {
        self.person.draw_from(cam, self.pose, scratch);
    }

    fn pieces(&self) -> Vec<String> {
        self.person.pieces(self.pose)
    }
}

impl Subject for HeldModel {
    fn label(&self) -> String {
        String::new()
    }

    fn frame(&self) -> usize {
        0
    }

    fn corners(&self) -> Vec<[f64; 3]> {
        HeldModel::corners(self, &self.at_rest())
    }

    fn draw(&self, cam: &StudioCam, scratch: &mut FrameScratch) {
        let lights = StudioLights::for_camera(cam);
        HeldModel::draw(self, &self.at_rest(), true, cam, &lights, scratch);
        MeshRenderer::flush_translucent(scratch);
    }

    fn pieces(&self) -> Vec<String> {
        HeldModel::pieces(self, &self.at_rest())
    }
}

/// Who the game shows at a pixel and who is really nearest there.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Fight {
    shown: Painter,
    nearest: Painter,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Seen {
    Right,
    /// The outline of a neighbouring cube moved by one pixel.
    Edge,
    Wrong(Fight),
}

struct Lens {
    size: [usize; 2],
    game: FrameScratch,
    unrounded: FrameScratch,
}

impl Lens {
    fn new(size: [u32; 2], depth: GameDepth) -> Self {
        let scratch = |mode| FrameScratch::new(size[0], size[1], 1, BgMode::Dark).with_depth(mode);
        Self {
            size: size.map(|side| side as usize),
            game: scratch(DepthMode::Game(depth)),
            unrounded: scratch(DepthMode::Unrounded),
        }
    }

    fn draw(&mut self, subject: &dyn Subject, camera: &StudioCam) {
        for scratch in [&mut self.game, &mut self.unrounded] {
            scratch.clear();
            subject.draw(camera, scratch);
        }
    }

    fn seen(&self) -> Vec<Seen> {
        let truth = self.unrounded.painters();
        let nearby = |i: usize, painter: Painter| {
            let [width, height] = self.size;
            let (x, y) = (i % width, i / width);
            (y.saturating_sub(1)..=(y + 1).min(height - 1)).any(|y| {
                let row = y * width;
                truth[row + x.saturating_sub(1)..=row + (x + 1).min(width - 1)].contains(&painter)
            })
        };
        let colors = self.game.colors().iter().zip(self.unrounded.colors());
        let painters = self.game.painters().iter().zip(truth);
        colors
            .zip(painters)
            .enumerate()
            .map(|(i, ((shown, expected), (&winner, &nearest)))| {
                let differs = || {
                    let mut channels = shown.iter().zip(expected);
                    channels.any(|(a, b)| a.abs_diff(*b) > VISIBLE)
                };
                if winner == nearest || !differs() {
                    Seen::Right
                } else if nearby(i, winner) {
                    Seen::Edge
                } else {
                    Seen::Wrong(Fight {
                        shown: winner,
                        nearest,
                    })
                }
            })
            .collect()
    }
}

fn grey([r, g, b, _]: [u8; 4]) -> [u8; 3] {
    let light = (u16::from(r) + 2 * u16::from(g) + u16::from(b)) / 4;
    [(light / 2 + 60) as u8; 3]
}

fn watch(
    subject: &dyn Subject,
    depth: GameDepth,
    corners: &[[f64; 3]],
    [yaw, pitch]: [f64; 2],
    (distance, zoom): (f64, f64),
) -> LookFlicker {
    let pixel = HALF_FIELD_OF_VIEW.to_radians().tan() / HALF_SCREEN / zoom;
    let (camera, size) = StudioCam::watching(corners, yaw, pitch, distance, pixel);
    let mut lens = Lens::new(size, depth);
    lens.draw(subject, &camera);
    let mut pixels: Vec<[u8; 3]> = lens.game.colors().iter().copied().map(grey).collect();
    let mut before = lens.seen();
    let mut fights: FxHashMap<Fight, u32> = FxHashMap::default();
    let (mut covered, mut edges) = (0usize, 0u32);
    for step in 1..=STEPS {
        lens.draw(subject, &camera.moved_back(step as f64 * STEP));
        covered += lens
            .unrounded
            .painters()
            .iter()
            .filter(|painter| **painter != Painter::NOBODY)
            .count();
        let now = lens.seen();
        for ((was, is), pixel) in before.iter().zip(&now).zip(&mut pixels) {
            match (was, is) {
                (Seen::Wrong(fight), Seen::Right | Seen::Edge)
                | (Seen::Right | Seen::Edge, Seen::Wrong(fight)) => {
                    *fights.entry(*fight).or_default() += 1;
                    *pixel = MARK;
                }
                (Seen::Edge, Seen::Right) | (Seen::Right, Seen::Edge) => edges += 1,
                _ => {}
            }
        }
        before = now;
    }
    let per_step = |count: u32| f64::from(count) / STEPS as f64;
    let flicked: u32 = fights.values().sum();
    let mut fights: Vec<(Fight, u32)> = fights.into_iter().collect();
    fights.sort_unstable_by_key(|&(fight, count)| (std::cmp::Reverse(count), fight));
    fights.truncate(LISTED_PAIRS);
    let pieces = subject.pieces();
    let name = |painter: Painter| match pieces.get(usize::from(painter.piece)) {
        Some(piece) => format!("{piece}#{}", painter.cube),
        None if painter == Painter::NOBODY => "background".to_owned(),
        None => format!("piece {}#{}", painter.piece, painter.cube),
    };
    LookFlicker {
        label: subject.label(),
        frame: subject.frame(),
        distance,
        zoom,
        yaw,
        flicker: per_step(flicked),
        share: f64::from(flicked) / covered.max(1) as f64,
        edges: per_step(edges),
        pairs: fights
            .into_iter()
            .map(|(fight, count)| PairFlicker {
                shown: name(fight.shown),
                hidden: name(fight.nearest),
                flicker: per_step(count),
            })
            .collect(),
        marks: Marks { size, pixels },
    }
}

/// Moves a camera away from every subject in small steps, from four sides and at each of `LOOKS`,
/// and counts the pixels where the depth buffer of the game keeps changing its mind: those that
/// start or stop to differ from a frame drawn without rounding. Outlines that move with the camera
/// move in both frames and do not count. Keeps the worst side of each look.
fn check(subjects: &[&dyn Subject], depth: GameDepth, [yaw, pitch]: [f64; 2]) -> FlickerReport {
    let looks = subjects
        .par_iter()
        .flat_map(|&subject| {
            let corners = subject.corners();
            LOOKS.into_par_iter().filter_map(move |look| {
                TURNS
                    .into_iter()
                    .map(|turn| watch(subject, depth, &corners, [yaw + turn, pitch], look))
                    .max_by(|a, b| a.flicker.total_cmp(&b.flicker))
            })
        })
        .collect();
    FlickerReport::new(looks)
}

impl People {
    /// Looks for flicker on every frame of every tile, starting from the view of the scene.
    pub fn check_flicker(&self) -> Result<FlickerReport, String> {
        let DepthMode::Game(depth) = self.depth else {
            return Err("a flicker check needs a scene with \"game_depth\"".into());
        };
        let people: Vec<PosedPerson> = self
            .tiles
            .iter()
            .flat_map(|person| {
                let poses = person.poses.iter().enumerate();
                poses.map(move |(frame, pose)| PosedPerson {
                    person,
                    frame,
                    pose,
                })
            })
            .collect();
        let subjects: Vec<&dyn Subject> = people.iter().map(|person| person as _).collect();
        Ok(check(&subjects, depth, self.view.unwrap_or(VIEW)))
    }
}

/// Looks for flicker on a model by itself: a gun, a vehicle or an item, also one of a block.
pub fn check_model_flicker(model: &Held, vanilla: Option<&Path>) -> Result<FlickerReport, String> {
    let model = HeldModel::load(model, vanilla)?;
    if HeldModel::corners(&model, &model.at_rest()).is_empty() {
        return Err("the model shows nothing".into());
    }
    Ok(check(&[&model], GameDepth::default(), VIEW))
}
