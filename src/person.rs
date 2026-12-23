//! Players posed by the caller, frame by frame, side by side under one camera (`preview-person`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Deserialize;

use crate::assets::{AssetPack, decode_png};
use crate::bedrock::{BedrockModel, BedrockPose};
use crate::math::{Aabb, Affine3x4};
use crate::player::{
    PlayerPose, PosedPart, VanillaStance, Wearable, body_root, load_player_skin, pose_from_parts,
    posed_corners, vanilla_stance_root,
};
use crate::preview::{
    BgMode, CharacterAppearance, FrameScratch, ItemRenderMesh, MeshRenderer, PlayerRenderAssets,
    StudioCam, StudioLights, VideoSink, WeaponAssembly, WeaponRenderConfig,
    compose_contact_sheet_rgb, compose_contact_sheet_rgba, label_height, rasterize_item_mesh,
    thirdperson_weapon_root, write_image_output,
};
use crate::renderer::Camera;
use crate::tacz::GunState;

const FRAMES_AT_ONCE: usize = 24;
const LARGEST_SIDE: u32 = 4096;

/// A picture or video of one or more posed players.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersonScene {
    pub tiles: Vec<PersonTile>,
    /// Yaw and pitch of a camera that fits every frame of every tile in a group.
    #[serde(default)]
    pub view: Option<[f64; 2]>,
    /// A camera that stands still instead; the feet are at the origin and the player faces -z.
    #[serde(default)]
    pub camera: Option<FixedCamera>,
    pub width: u32,
    pub height: u32,
    #[serde(default = "one")]
    pub columns: u32,
    #[serde(default = "default_fps")]
    pub fps: u32,
    #[serde(default)]
    pub background: Background,
    #[serde(default)]
    pub floor: bool,
}

/// One player with everything they wear and hold.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersonTile {
    #[serde(default)]
    pub label: String,
    /// Tiles of one group are drawn to one scale.
    #[serde(default)]
    pub group: String,
    #[serde(default)]
    pub skin: Option<PathBuf>,
    #[serde(default)]
    pub slim: bool,
    /// Geometry and texture of each 3D wearable.
    #[serde(default)]
    pub wearables: Vec<[PathBuf; 2]>,
    #[serde(default)]
    pub held: Option<Held>,
    /// Without frames the tile has nobody in it.
    pub frames: Vec<PersonFrame>,
    /// Whether a tile shorter than the video starts over; otherwise its last frame stays.
    #[serde(default)]
    pub looped: bool,
}

/// What the right hand holds.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Held {
    /// A TaCZ gun with the third-person scale of its display.
    Gun {
        geo: PathBuf,
        texture: PathBuf,
        scale: f64,
    },
    /// A Java item model from resource folders, the last one on top.
    Item { id: String, assets: Vec<PathBuf> },
}

/// A posed player in the units of the game's model parts.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersonFrame {
    #[serde(default)]
    pub stance: Stance,
    /// Move in blocks and turn in radians of the whole player.
    pub body: [f64; 6],
    /// Pivot in pixels, turn and bend in radians of the head, torso, right and left arm, right and
    /// left leg.
    pub parts: [[f64; 7]; 6],
    /// Move in pixels and turn in radians of the held item inside the hand.
    #[serde(default)]
    pub item: [f64; 6],
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stance {
    #[default]
    Stand,
    Crouch,
    Lie,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixedCamera {
    pub eye: [f64; 3],
    pub yaw: f64,
    pub pitch: f64,
    pub fov: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Background {
    #[default]
    Dark,
    Light,
    Transparent,
}

fn one() -> u32 {
    1
}

fn default_fps() -> u32 {
    30
}

impl PersonFrame {
    fn pose(&self) -> PlayerPose {
        let split = |[x, y, z, rx, ry, rz]: [f64; 6]| ([x, y, z], [rx, ry, rz]);
        let part = |values: [f64; 6], bend: f64| {
            let (pivot_px, turn) = split(values);
            PosedPart {
                pivot_px,
                turn,
                scale: [1.0; 3],
                bend,
            }
        };
        let (moved, turn) = split(self.body);
        let stance = match self.stance {
            Stance::Stand => VanillaStance::Standing,
            Stance::Crouch => VanillaStance::Crouching,
            Stance::Lie => VanillaStance::Prone,
        };
        pose_from_parts(
            &vanilla_stance_root(stance).mul(&body_root(moved, turn)),
            &self
                .parts
                .map(|[x, y, z, rx, ry, rz, bend]| part([x, y, z, rx, ry, rz], bend)),
            &part(self.item, 0.0),
        )
    }
}

impl PersonScene {
    /// Parses and checks a scene file.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let scene: Self =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid people scene: {e}"))?;
        if scene.tiles.iter().all(|tile| tile.frames.is_empty()) {
            return Err("a people scene needs a tile with at least one frame".into());
        }
        if scene.view.is_some() == scene.camera.is_some() {
            return Err("a people scene needs either \"view\" or \"camera\"".into());
        }
        let side = 16..=LARGEST_SIDE;
        if !side.contains(&scene.width) || !side.contains(&scene.height) || scene.fps == 0 {
            return Err(format!(
                "a tile must be 16..{LARGEST_SIDE} pixels on each side and fps at least 1"
            ));
        }
        Ok(scene)
    }

    fn place_camera(&self, corners: &[[f64; 3]]) -> StudioCam {
        let Some(fixed) = self.camera else {
            let [yaw, pitch] = self.view.unwrap_or_default();
            let labelled = self.tiles.iter().any(|tile| !tile.label.is_empty());
            let headroom = if labelled {
                label_height(self.width)
            } else {
                0
            };
            return StudioCam::enclosing(corners, yaw, pitch, self.width, self.height, headroom);
        };
        StudioCam::from_camera(Camera {
            x: fixed.eye[0],
            y: fixed.eye[1],
            z: fixed.eye[2],
            yaw: fixed.yaw,
            pitch: fixed.pitch,
            fov: fixed.fov,
            width: self.width,
            height: self.height,
            night_vision: false,
            view_distance: None,
        })
    }
}

enum HeldModel {
    Gun(Box<WeaponAssembly>, f64),
    Item(ItemRenderMesh),
}

impl HeldModel {
    fn load(held: &Held, vanilla: Option<&Path>) -> Result<Self, String> {
        match held {
            Held::Gun {
                geo,
                texture,
                scale,
            } => {
                let read = |path: &Path| {
                    std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))
                };
                let model = BedrockModel::parse(&read(geo)?, None)
                    .map_err(|e| format!("{}: {e}", geo.display()))?;
                let texture = decode_png(&read(texture)?)
                    .map(Arc::new)
                    .ok_or_else(|| format!("invalid PNG texture: {}", texture.display()))?;
                let assembly = WeaponAssembly {
                    model,
                    texture,
                    attachments: Vec::new(),
                };
                Ok(Self::Gun(Box::new(assembly), *scale))
            }
            Held::Item { id, assets } => AssetPack::open_layered(vanilla, assets)?
                .resolve_item(id)
                .map(|item| Self::Item(ItemRenderMesh::from_baked_item(item, None)))
                .ok_or_else(|| format!("item model {id:?} not found or empty")),
        }
    }
}

struct Person {
    label: String,
    assets: PlayerRenderAssets,
    held: Option<Arc<HeldModel>>,
    poses: Vec<PlayerPose>,
    looped: bool,
    camera: StudioCam,
    floor: Option<Aabb>,
}

impl Person {
    fn at(&self, frame: usize) -> Option<&PlayerPose> {
        if self.looped {
            self.poses.iter().cycle().nth(frame)
        } else {
            self.poses.get(frame).or(self.poses.last())
        }
    }

    fn weapon_config(scale: f64) -> WeaponRenderConfig<'static> {
        WeaponRenderConfig {
            tp_scale: scale,
            gun_state: Some(GunState::default()),
            ..WeaponRenderConfig::default()
        }
    }

    fn corners(&self, pose: &PlayerPose) -> Vec<[f64; 3]> {
        let mut found: Vec<[f64; 3]> = self
            .assets
            .visible_skin(pose)
            .into_iter()
            .flat_map(|(quads, world)| posed_corners(&[(quads.into(), world)]).collect::<Vec<_>>())
            .collect();
        for wearable in &self.assets.wearables {
            found.extend(posed_corners(&wearable.posed_quads(pose)));
        }
        match self.held.as_deref() {
            Some(HeldModel::Gun(assembly, scale)) => {
                let mut bones = BedrockPose::default();
                Self::weapon_config(*scale).evaluate_weapon_pose_3p(
                    &assembly.model,
                    0.0,
                    &mut bones,
                );
                let root = thirdperson_weapon_root(&assembly.model, &bones, pose, *scale);
                let hidden = |i: usize| !bones.visible[i] || bones.skip_self_quads[i];
                for (i, bone) in assembly.model.bones.iter().enumerate() {
                    if !hidden(i) {
                        let world = root.mul(&bones.world_mats[i]);
                        found.extend(posed_corners(&[(bone.quads.as_slice().into(), world)]));
                    }
                }
            }
            Some(HeldModel::Item(mesh)) => {
                let world = item_root(mesh, pose);
                for batch in &mesh.batches {
                    found.extend(posed_corners(&[(batch.quads.as_slice().into(), world)]));
                }
            }
            None => {}
        }
        found
    }

    fn draw(&self, frame: usize, scratch: &mut FrameScratch) {
        scratch.clear();
        let Some(pose) = self.at(frame) else {
            return;
        };
        let cam = &self.camera;
        let lights = StudioLights::for_camera(cam);
        if let Some(bounds) = self.floor {
            MeshRenderer::rasterize_studio_floor(bounds, 0.0, scratch.bg, cam, &lights, scratch);
        }
        let root = Affine3x4::IDENTITY;
        MeshRenderer::rasterize_character_3p(&self.assets, pose, &root, cam, &lights, scratch);
        match self.held.as_deref() {
            Some(HeldModel::Gun(assembly, scale)) => {
                let cfg = Self::weapon_config(*scale);
                cfg.evaluate_weapon_pose_3p(&assembly.model, 0.0, &mut scratch.pose);
                let root = thirdperson_weapon_root(&assembly.model, &scratch.pose, pose, *scale);
                MeshRenderer::rasterize_weapon_with_config(
                    assembly, &cfg, &root, cam, &lights, scratch,
                );
            }
            Some(HeldModel::Item(mesh)) => {
                rasterize_item_mesh(mesh, &item_root(mesh, pose), cam, &lights, scratch);
            }
            None => {}
        }
        MeshRenderer::flush_translucent(scratch);
    }
}

fn item_root(mesh: &ItemRenderMesh, pose: &PlayerPose) -> Affine3x4 {
    pose.right_hand_item_mount
        .mul(&mesh.display_root("thirdperson_righthand"))
}

/// A scene with its models loaded and its cameras placed.
pub struct People {
    tiles: Vec<Person>,
    background: BgMode,
    width: u32,
    height: u32,
    columns: u32,
    fps: u32,
}

impl People {
    /// Loads every model of `scene` once and fits one camera to all frames of every group.
    pub fn load(scene: &PersonScene, vanilla: Option<&Path>) -> Result<Self, String> {
        let mut held_models: Vec<(&Held, Arc<HeldModel>)> = Vec::new();
        let mut worn: FxHashMap<&[PathBuf; 2], Arc<Wearable>> = FxHashMap::default();
        let mut tiles = Vec::with_capacity(scene.tiles.len());
        let unplaced = StudioCam::enclosing(&[[0.0; 3]], 0.0, 0.0, scene.width, scene.height, 0);
        for tile in &scene.tiles {
            for files in &tile.wearables {
                if !worn.contains_key(files) {
                    worn.insert(files, Arc::new(Wearable::load(&files[0], &files[1])?));
                }
            }
            let held = match &tile.held {
                None => None,
                Some(held) => match held_models.iter().find(|(known, _)| *known == held) {
                    Some((_, model)) => Some(model.clone()),
                    None => {
                        let model = Arc::new(HeldModel::load(held, vanilla)?);
                        held_models.push((held, model.clone()));
                        Some(model)
                    }
                },
            };
            let skin = tile.skin.as_deref().map(load_player_skin).transpose()?;
            tiles.push(Person {
                label: tile.label.clone(),
                assets: PlayerRenderAssets::from_appearance(&CharacterAppearance {
                    skin,
                    slim: tile.slim,
                    wearables: tile.wearables.iter().map(|w| worn[w].clone()).collect(),
                    ..CharacterAppearance::default()
                }),
                held,
                poses: tile.frames.iter().map(PersonFrame::pose).collect(),
                looped: tile.looped,
                camera: unplaced,
                floor: None,
            });
        }
        let mut groups: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
        for (i, tile) in scene.tiles.iter().enumerate() {
            groups.entry(&tile.group).or_default().push(i);
        }
        for members in groups.into_values() {
            let corners: Vec<[f64; 3]> = members
                .par_iter()
                .map(|&i| &tiles[i])
                .flat_map(|person| person.poses.par_iter().flat_map_iter(|p| person.corners(p)))
                .collect();
            let camera = scene.place_camera(&corners);
            let floor = scene.floor.then(|| {
                corners
                    .iter()
                    .map(|&[x, y, z]| Aabb::new(x, y, z, x, y, z))
                    .fold(Aabb::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), Aabb::union)
            });
            for i in members {
                (tiles[i].camera, tiles[i].floor) = (camera, floor);
            }
        }
        Ok(Self {
            tiles,
            background: match scene.background {
                Background::Dark => BgMode::Dark,
                Background::Light => BgMode::Light,
                Background::Transparent => BgMode::Transparent,
            },
            width: scene.width,
            height: scene.height,
            columns: scene.columns,
            fps: scene.fps,
        })
    }

    fn sheet(&self, frame: usize, ssaa: u32, see_through: bool) -> (u32, u32, Vec<u8>) {
        let mut tiles: Vec<(&str, Vec<u8>)> = self
            .tiles
            .par_iter()
            .map_init(
                || FrameScratch::new(self.width, self.height, ssaa, self.background),
                |scratch, person| {
                    person.draw(frame, scratch);
                    let mut pixels = Vec::new();
                    if see_through {
                        scratch.downsample_rgba(&mut pixels);
                    } else {
                        scratch.downsample_rgb(&mut pixels);
                    }
                    (person.label.as_str(), pixels)
                },
            )
            .collect();
        if tiles.len() == 1 && tiles[0].0.is_empty() {
            return (self.width, self.height, tiles.remove(0).1);
        }
        let (width, height, columns) = (self.width, self.height, self.columns);
        if see_through {
            compose_contact_sheet_rgba(&tiles, width, height, columns, [64, 72, 86, 255])
        } else {
            let border = if self.background == BgMode::Light {
                [180, 188, 198]
            } else {
                [48, 56, 70]
            };
            compose_contact_sheet_rgb(&tiles, width, height, columns, border)
        }
    }

    /// Writes the first frame of every tile.
    pub fn write_image(&self, out: &Path) -> Result<(), String> {
        let see_through = self.background == BgMode::Transparent;
        let (width, height, pixels) = self.sheet(0, 2, see_through);
        write_image_output(out, width, height, &pixels, see_through).map(|_| ())
    }

    /// Writes all tiles moving together for as long as the longest of them.
    pub fn write_video(&self, out: &Path) -> Result<(), String> {
        let frames = self.tiles.iter().map(|t| t.poses.len()).max().unwrap_or(1);
        let mut sink: Option<VideoSink> = None;
        for start in (0..frames).step_by(FRAMES_AT_ONCE) {
            let sheets: Vec<_> = (start..(start + FRAMES_AT_ONCE).min(frames))
                .into_par_iter()
                .map(|frame| self.sheet(frame, 2, false))
                .collect();
            for (width, height, pixels) in sheets {
                let sink = match &mut sink {
                    Some(open) => open,
                    None => sink.insert(VideoSink::open(out, width, height, self.fps)?),
                };
                sink.write_frame(&pixels)?;
            }
        }
        sink.map_or(Ok(()), VideoSink::finish)
    }
}
