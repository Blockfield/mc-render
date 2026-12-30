//! Players posed by the caller, frame by frame, side by side under one camera (`preview-person`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Deserialize;

use crate::assets::{AssetPack, TexImage, decode_png};
use crate::bedrock::{BedrockBone, BedrockModel, BedrockPose};
use crate::cloth::Wind;
use crate::depth::{DepthMode, GameDepth};
#[cfg(feature = "gpu")]
use crate::math::Vec3;
use crate::math::{Aabb, Affine3x4};
use crate::optics::Viewer;
use crate::player::{
    PlayerPose, PosedPart, VanillaStance, Wearable, body_root, hand_matrix, load_player_skin,
    pose_from_parts, posed_corners, vanilla_stance_root,
};
use crate::preview::{
    BgMode, CharacterAppearance, FrameScratch, ItemRenderMesh, MeshRenderer, PlayerRenderAssets,
    StudioCam, StudioLights, VideoSink, WeaponAssembly, WeaponAttachment, WeaponRenderConfig,
    compose_contact_sheet_rgb, compose_contact_sheet_rgba, label_height, rasterize_item_mesh,
    thirdperson_weapon_root, write_image_output,
};
use crate::renderer::Camera;
use crate::tacz::GunState;
#[cfg(feature = "gpu")]
use crate::{
    bedrock::BedrockQuad,
    mesh::{Finish, GLOWS, Mesh, Textures, polished},
};

const FRAMES_AT_ONCE: usize = 24;
const SKIN_PARTS: [&str; 6] = [
    "head", "torso", "rightArm", "leftArm", "rightLeg", "leftLeg",
];
const LARGEST_SIDE: u32 = 4096;
#[cfg(feature = "gpu")]
const GUN_GLOSS: f32 = 0.5;
#[cfg(feature = "gpu")]
const GUN_POLISH: f32 = 0.6;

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
    pub light: Light,
    #[serde(default)]
    pub floor: bool,
    /// Whether edges are smoothed; the game itself takes only the centre of each pixel.
    #[serde(default = "yes")]
    pub smooth: bool,
    /// Rounds depth as the game does, so that faces lying too close show through each other.
    #[serde(default)]
    pub game_depth: Option<GameDepth>,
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
        /// What the gun wears, each written like `--attach` of `preview-weapon`.
        #[serde(default)]
        attachments: Vec<String>,
    },
    /// A Java item model from resource folders, the last one on top.
    Item { id: String, assets: Vec<PathBuf> },
}

/// A posed player in the units of the game's model parts.
#[derive(Debug, Clone, Deserialize)]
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
    /// Bones of the gun a clip moves by themselves; bones the gun lacks are left out.
    #[serde(default)]
    pub gun_parts: Vec<GunPart>,
    /// A bone of the gun in the left hand, e.g. the round of a reload.
    #[serde(default)]
    pub left_hand: Option<GunPart>,
    /// Whether the gun has rounds to show.
    #[serde(default = "yes")]
    pub loaded: bool,
    /// What pulls the loose parts of the clothes; without it they stay as they are sewn.
    #[serde(default)]
    pub wind: Option<Wind>,
}

/// One bone of a gun with everything under it.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GunPart {
    pub bone: String,
    /// Move in pixels and turn in radians, in the axes of the game's model (y down).
    pub at: [f64; 6],
    #[serde(default = "yes")]
    pub shown: bool,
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

/// What the players are lit with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Light {
    /// Lights that follow the camera.
    #[default]
    Studio,
    /// Noon in the game's Overworld, where the player faces north.
    Game,
}

impl Light {
    fn seen_by(self, cam: &StudioCam) -> StudioLights {
        match self {
            Self::Studio => StudioLights::for_camera(cam),
            Self::Game => StudioLights::overworld(cam),
        }
    }
}

fn one() -> u32 {
    1
}

fn yes() -> bool {
    true
}

fn default_fps() -> u32 {
    30
}

fn part(values: [f64; 6], bend: f64) -> PosedPart {
    let [x, y, z, rx, ry, rz] = values;
    PosedPart {
        pivot_px: [x, y, z],
        turn: [rx, ry, rz],
        scale: [1.0; 3],
        bend,
    }
}

/// The root matrix and the bones a held model is drawn with.
type Placed = (Affine3x4, BedrockPose);

/// A frame with its matrices; `left_hand` is where the game holds things in the left hand.
pub(crate) struct Posed {
    player: PlayerPose,
    left_hand: Affine3x4,
    frame: PersonFrame,
}

impl Posed {
    fn new(frame: &PersonFrame, slim: bool) -> Self {
        let [x, y, z, rx, ry, rz] = frame.body;
        let stance = match frame.stance {
            Stance::Stand => VanillaStance::Standing,
            Stance::Crouch => VanillaStance::Crouching,
            Stance::Lie => VanillaStance::Prone,
        };
        let root = vanilla_stance_root(stance).mul(&body_root([x, y, z], [rx, ry, rz]));
        let parts = frame
            .parts
            .map(|[x, y, z, rx, ry, rz, bend]| part([x, y, z, rx, ry, rz], bend));
        Self {
            player: PlayerPose {
                wind: frame.wind,
                ..pose_from_parts(&root, &parts, &part(frame.item, 0.0), slim)
            },
            left_hand: hand_matrix(&root, &parts[3], if slim { -0.5 } else { 0.0 }),
            frame: frame.clone(),
        }
    }

    /// Moves, hides and shows the bones of the gun this frame has a say about.
    fn move_gun_parts(&self, model: &BedrockModel, bones: &mut BedrockPose) {
        for moved in &self.frame.gun_parts {
            let Some(&index) = model.bone_index.get(&moved.bone) else {
                continue;
            };
            let [x, y, z, rx, ry, rz] = moved.at;
            let shift = in_gun_axes(&part([x, y, z, 0.0, 0.0, 0.0], 0.0).matrix());
            let turn = in_gun_axes(&part([0.0, 0.0, 0.0, rx, ry, rz], 0.0).matrix());
            let [px, py, pz] = model.bones[index].pivot;
            let parent = parent_matrix(model, bones, index);
            let was = bones.world_mats[index];
            let now = parent
                .mul(&shift)
                .mul(&inverse(&parent))
                .mul(&was)
                .mul(&Affine3x4::translation(px, py, pz))
                .mul(&turn)
                .mul(&Affine3x4::translation(-px, -py, -pz));
            let by = now.mul(&inverse(&was));
            let changes = bones.visible[index] != moved.shown;
            if moved.bone == "additional_magazine" {
                bones.additional_magazine_active = moved.shown;
            }
            for i in carried_by(model, index) {
                bones.world_mats[i] = by.mul(&bones.world_mats[i]);
                if changes {
                    bones.visible[i] = moved.shown;
                }
                if !moved.shown {
                    bones.in_magazine[i] = None;
                }
            }
        }
    }

    /// The bone in the left hand alone, from the gun at rest, and the matrix that takes it there.
    fn in_left_hand(&self, model: &BedrockModel, rest: &BedrockPose, scale: f64) -> Option<Placed> {
        let held = self.frame.left_hand.as_ref().filter(|held| held.shown)?;
        let &index = model.bone_index.get(&held.bone)?;
        let [px, py, pz] = model.bones[index].pivot;
        let root = self
            .left_hand
            .mul(&part(held.at, 0.0).matrix())
            .mul(&Affine3x4::scale(-scale, -scale, scale))
            .mul(&Affine3x4::translation(-px, -py, -pz))
            .mul(&inverse(&parent_matrix(model, rest, index)));
        let mut alone = rest.clone();
        alone.visible.fill(false);
        alone.in_magazine.fill(None);
        for i in carried_by(model, index) {
            alone.visible[i] = true;
        }
        Some((root, alone))
    }

    /// The gun in the right hand and what the left hand holds of it.
    fn guns(&self, model: &BedrockModel, scale: f64) -> Vec<Placed> {
        let mut bones = BedrockPose::default();
        HeldModel::weapon_config(scale, self.frame.loaded)
            .evaluate_weapon_pose_3p(model, 0.0, &mut bones);
        let root = thirdperson_weapon_root(model, &bones, &self.player, scale);
        let left = self.in_left_hand(model, &bones, scale);
        self.move_gun_parts(model, &mut bones);
        std::iter::once((root, bones)).chain(left).collect()
    }
}

/// A matrix of the game's model parts in the axes of a gun.
fn in_gun_axes(matrix: &Affine3x4) -> Affine3x4 {
    let axes = Affine3x4::scale(-1.0, -1.0, 1.0);
    axes.mul(matrix).mul(&axes)
}

fn inverse(matrix: &Affine3x4) -> Affine3x4 {
    matrix.invert().expect("a gun at rest has no flat bones")
}

fn parent_matrix(model: &BedrockModel, bones: &BedrockPose, index: usize) -> Affine3x4 {
    model.bones[index]
        .parent
        .map_or(Affine3x4::IDENTITY, |parent| bones.world_mats[parent])
}

/// A bone and every bone it carries; a parent always comes before its children.
fn carried_by(model: &BedrockModel, index: usize) -> Vec<usize> {
    let mut found = vec![index];
    for (i, bone) in model.bones.iter().enumerate() {
        if bone.parent.is_some_and(|parent| found.contains(&parent)) {
            found.push(i);
        }
    }
    found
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
        scene.game_depth.map_or(Ok(()), GameDepth::validate)?;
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

pub(crate) enum HeldModel {
    Gun(Box<WeaponAssembly>, f64),
    Item(ItemRenderMesh),
}

impl HeldModel {
    pub(crate) fn load(held: &Held, vanilla: Option<&Path>) -> Result<Self, String> {
        match held {
            Held::Gun {
                geo,
                texture,
                scale,
                attachments,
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
                    attachments: attachments
                        .iter()
                        .map(|spec| WeaponAttachment::load(spec))
                        .collect::<Result<_, _>>()?,
                };
                Ok(Self::Gun(Box::new(assembly), *scale))
            }
            Held::Item { id, assets } => AssetPack::open_layered(vanilla, assets)?
                .resolve_item(id)
                .map(|item| Self::Item(ItemRenderMesh::from_baked_item(item, None)))
                .ok_or_else(|| format!("item model {id:?} not found or empty")),
        }
    }

    fn weapon_config(scale: f64, loaded: bool) -> WeaponRenderConfig<'static> {
        WeaponRenderConfig {
            tp_scale: scale,
            gun_state: Some(GunState {
                ammo: loaded.into(),
                ..GunState::default()
            }),
            ..WeaponRenderConfig::default()
        }
    }

    /// Where the hands of a posed player hold the model.
    fn placed(&self, posed: &Posed) -> Vec<Placed> {
        match self {
            Self::Gun(assembly, scale) => posed.guns(&assembly.model, *scale),
            Self::Item(mesh) => {
                let mount = &posed.player.right_hand_item_mount;
                let root = mount.mul(&mesh.display_root("thirdperson_righthand"));
                vec![(root, BedrockPose::default())]
            }
        }
    }

    /// The model alone, at rest and loaded.
    pub(crate) fn at_rest(&self) -> Vec<Placed> {
        let mut bones = BedrockPose::default();
        if let Self::Gun(assembly, scale) = self {
            Self::weapon_config(*scale, true).evaluate_weapon_pose_3p(
                &assembly.model,
                0.0,
                &mut bones,
            );
        }
        vec![(Affine3x4::IDENTITY, bones)]
    }

    pub(crate) fn corners(&self, placed: &[Placed]) -> Vec<[f64; 3]> {
        let mut found = Vec::new();
        for (root, bones) in placed {
            match self {
                Self::Gun(assembly, _) => {
                    for (i, bone) in shown_bones(&assembly.model, bones) {
                        let world = root.mul(&bones.world_mats[i]);
                        found.extend(posed_corners(&[(bone.quads.as_slice().into(), world)]));
                    }
                }
                Self::Item(mesh) => {
                    for batch in &mesh.batches {
                        found.extend(posed_corners(&[(batch.quads.as_slice().into(), *root)]));
                    }
                }
            }
        }
        found
    }

    pub(crate) fn draw(
        &self,
        placed: &[Placed],
        loaded: bool,
        cam: &StudioCam,
        lights: &StudioLights,
        scratch: &mut FrameScratch,
    ) {
        for (root, bones) in placed {
            match self {
                Self::Gun(assembly, scale) => {
                    let cfg = Self::weapon_config(*scale, loaded);
                    scratch.pose = bones.clone();
                    MeshRenderer::rasterize_weapon_with_config(
                        assembly,
                        &cfg,
                        Viewer::Bystander,
                        root,
                        cam,
                        lights,
                        scratch,
                    );
                }
                Self::Item(mesh) => rasterize_item_mesh(mesh, root, cam, lights, scratch),
            }
        }
    }

    /// Names of the pieces `draw` draws, in its order.
    pub(crate) fn pieces(&self, placed: &[Placed]) -> Vec<String> {
        match self {
            Self::Gun(assembly, _) => placed
                .iter()
                .flat_map(|(_, bones)| shown_bones(&assembly.model, bones))
                .map(|(_, bone)| bone.name.clone())
                .collect(),
            Self::Item(mesh) => vec!["element".to_owned(); mesh.batches.len()],
        }
    }
}

fn shown_bones<'a>(
    model: &'a BedrockModel,
    bones: &'a BedrockPose,
) -> impl Iterator<Item = (usize, &'a BedrockBone)> {
    model.bones.iter().enumerate().filter(|(i, bone)| {
        bones.visible[*i] && !bones.skip_self_quads[*i] && !bone.quads.is_empty()
    })
}

pub(crate) struct Person {
    pub(crate) label: String,
    assets: PlayerRenderAssets,
    held: Option<Arc<HeldModel>>,
    pub(crate) poses: Vec<Posed>,
    looped: bool,
    light: Light,
    camera: StudioCam,
    floor: Option<Aabb>,
}

impl Person {
    fn at(&self, frame: usize) -> Option<&Posed> {
        if self.looped {
            self.poses.iter().cycle().nth(frame)
        } else {
            self.poses.get(frame).or(self.poses.last())
        }
    }

    pub(crate) fn corners(&self, posed: &Posed) -> Vec<[f64; 3]> {
        let pose = &posed.player;
        let mut found: Vec<[f64; 3]> = self
            .assets
            .visible_skin(pose)
            .into_iter()
            .flat_map(|(quads, world)| posed_corners(&[(quads.into(), world)]).collect::<Vec<_>>())
            .collect();
        for wearable in &self.assets.wearables {
            found.extend(posed_corners(&wearable.posed_quads(pose)));
        }
        if let Some(held) = self.held.as_deref() {
            found.extend(held.corners(&held.placed(posed)));
        }
        found
    }

    fn draw(&self, frame: usize, scratch: &mut FrameScratch) {
        scratch.clear();
        let Some(posed) = self.at(frame) else {
            return;
        };
        let cam = &self.camera;
        if let Some(bounds) = self.floor {
            let lights = StudioLights::for_camera(cam);
            MeshRenderer::rasterize_studio_floor(bounds, 0.0, scratch.bg, cam, &lights, scratch);
        }
        self.draw_from(cam, posed, scratch);
    }

    pub(crate) fn draw_from(&self, cam: &StudioCam, posed: &Posed, scratch: &mut FrameScratch) {
        let pose = &posed.player;
        let lights = self.light.seen_by(cam);
        let root = Affine3x4::IDENTITY;
        MeshRenderer::rasterize_character_3p(&self.assets, pose, &root, cam, &lights, scratch);
        if let Some(held) = self.held.as_deref() {
            held.draw(
                &held.placed(posed),
                posed.frame.loaded,
                cam,
                &lights,
                scratch,
            );
        }
        MeshRenderer::flush_translucent(scratch);
    }

    /// Names of the pieces `draw_from` draws after a cleared frame, in its order.
    pub(crate) fn pieces(&self, posed: &Posed) -> Vec<String> {
        let pose = &posed.player;
        let skin = self.assets.visible_skin(pose).len();
        let worn = self.assets.wearables.iter();
        SKIN_PARTS[..skin]
            .iter()
            .map(|part| format!("skin {part}"))
            .chain(worn.flat_map(|worn| worn.posed_bones().map(str::to_owned)))
            .chain(
                self.held
                    .iter()
                    .flat_map(|held| held.pieces(&held.placed(posed))),
            )
            .collect()
    }
}

/// Models of people, each file loaded once.
struct Models<'a> {
    vanilla: Option<&'a Path>,
    game_order: bool,
    held: Vec<(&'a Held, Arc<HeldModel>)>,
    worn: FxHashMap<&'a [PathBuf; 2], Arc<Wearable>>,
    skins: FxHashMap<&'a Path, Arc<TexImage>>,
}

impl<'a> Models<'a> {
    fn new(vanilla: Option<&'a Path>, game_order: bool) -> Self {
        Self {
            vanilla,
            game_order,
            held: Vec::new(),
            worn: FxHashMap::default(),
            skins: FxHashMap::default(),
        }
    }

    fn skin(&mut self, file: &'a Path) -> Result<Arc<TexImage>, String> {
        if let Some(skin) = self.skins.get(file) {
            return Ok(skin.clone());
        }
        let skin = load_player_skin(file)?;
        self.skins.insert(file, skin.clone());
        Ok(skin)
    }

    fn hold(&mut self, held: &'a Held) -> Result<Arc<HeldModel>, String> {
        if let Some((_, model)) = self.held.iter().find(|(known, _)| *known == held) {
            return Ok(model.clone());
        }
        let model = Arc::new(HeldModel::load(held, self.vanilla)?);
        self.held.push((held, model.clone()));
        Ok(model)
    }

    fn dress(
        &mut self,
        tile: &'a PersonTile,
    ) -> Result<(PlayerRenderAssets, Option<Arc<HeldModel>>), String> {
        for files in &tile.wearables {
            if !self.worn.contains_key(files) {
                let mut model = Wearable::load(&files[0], &files[1])?;
                if self.game_order {
                    model.draw_in_game_order();
                }
                self.worn.insert(files, Arc::new(model));
            }
        }
        let held = tile.held.as_ref().map(|held| self.hold(held)).transpose()?;
        let assets = PlayerRenderAssets::from_appearance(&CharacterAppearance {
            skin: tile
                .skin
                .as_deref()
                .map(|skin| self.skin(skin))
                .transpose()?,
            slim: tile.slim,
            wearables: tile
                .wearables
                .iter()
                .map(|files| self.worn[files].clone())
                .collect(),
            ..CharacterAppearance::default()
        });
        Ok((assets, held))
    }
}

impl PersonTile {
    fn poses(&self) -> Vec<Posed> {
        self.frames
            .iter()
            .map(|frame| Posed::new(frame, self.slim))
            .collect()
    }
}

/// People who stand in a world instead of on a sheet of tiles.
#[cfg(feature = "gpu")]
pub(crate) struct Cast {
    people: Vec<(PlayerRenderAssets, Option<Arc<HeldModel>>, Vec<Posed>)>,
}

#[cfg(feature = "gpu")]
impl HeldModel {
    /// How much a gun is scaled wherever it is, in the hands or on its own.
    pub(crate) fn size(&self) -> Affine3x4 {
        match self {
            Self::Gun(_, scale) => Affine3x4::scale(*scale, *scale, *scale),
            Self::Item(_) => Affine3x4::IDENTITY,
        }
    }

    /// The models of a list, those that are the same loaded once.
    pub(crate) fn load_all<'a>(
        list: impl Iterator<Item = &'a Held>,
        vanilla: Option<&'a Path>,
    ) -> Result<Vec<Arc<Self>>, String> {
        let mut models = Models::new(vanilla, false);
        list.map(|held| models.hold(held)).collect()
    }
}

#[cfg(feature = "gpu")]
impl Cast {
    pub(crate) fn load(tiles: &[&PersonTile], vanilla: Option<&Path>) -> Result<Self, String> {
        let mut models = Models::new(vanilla, false);
        let mut dressed = Vec::with_capacity(tiles.len());
        for tile in tiles {
            if tile.frames.is_empty() {
                return Err("a person needs at least one frame".to_owned());
            }
            dressed.push((*tile, models.dress(tile)?));
        }
        let people = dressed
            .into_par_iter()
            .map(|(tile, (assets, held))| (assets, held, tile.poses()))
            .collect();
        Ok(Self { people })
    }

    /// Where the gun of person `index` ends in every frame, and where it points; none without a gun.
    pub(crate) fn barrels(&self, index: usize) -> Option<Vec<[[f64; 3]; 2]>> {
        let (_, held, poses) = &self.people[index];
        let held = held.as_deref()?;
        let HeldModel::Gun(gun, _) = held else {
            return None;
        };
        let &bone = gun.model.bone_index.get("muzzle_flash")?;
        let [x, y, z] = gun.model.bones[bone].pivot;
        let ends = poses.iter().map(|posed| {
            let (root, bones) = &held.placed(posed)[0];
            let matrix = root.mul(&bones.world_mats[bone]);
            let (dx, dy, dz) = matrix.apply_dir(0.0, 0.0, -1.0);
            let ahead = Vec3::new(dx, dy, dz).normalized();
            [
                matrix.apply_point(x, y, z).into(),
                [ahead.x, ahead.y, ahead.z],
            ]
        });
        Some(ends.collect())
    }

    /// How far person `index` has moved in `frame` from where the shot puts them.
    pub(crate) fn shift(&self, index: usize, frame: usize) -> [f64; 3] {
        let (_, _, poses) = &self.people[index];
        let [x, y, z, ..] = poses[frame % poses.len()].frame.body;
        [x, y, z]
    }

    /// Numbers the images that [`Self::add`] draws with.
    pub(crate) fn register(&self, images: &mut Textures) {
        for (assets, held, _) in &self.people {
            images.id(&assets.skin);
            for worn in &assets.wearables {
                images.id(&worn.texture);
            }
            if let Some(held) = held {
                held.register(images);
            }
        }
    }

    /// Adds person `index` as posed in `frame`, with the feet at `place`.
    pub(crate) fn add(
        &self,
        index: usize,
        frame: usize,
        place: &Affine3x4,
        into: &mut Mesh,
        images: &Textures,
    ) {
        let (assets, held, poses) = &self.people[index];
        let posed = &poses[frame % poses.len()];
        let mut put = |quads: &[BedrockQuad], world: &Affine3x4, image: &Arc<TexImage>| {
            let world = place.mul(world);
            add_quads(quads, &world, image, Finish::default(), into, images);
        };
        for (quads, world) in assets.visible_skin(&posed.player) {
            put(quads, &world, &assets.skin);
        }
        for worn in &assets.wearables {
            for (quads, world) in worn.posed_quads(&posed.player) {
                put(&quads, &world, &worn.texture);
            }
        }
        if let Some(held) = held {
            held.add(&held.placed(posed), place, into, images);
        }
    }
}

#[cfg(feature = "gpu")]
impl HeldModel {
    /// Numbers the images that [`Self::add`] draws with.
    pub(crate) fn register(&self, images: &mut Textures) {
        match self {
            Self::Gun(gun, _) => {
                images.id(&gun.texture);
            }
            Self::Item(item) => {
                for batch in &item.batches {
                    images.id(&batch.texture);
                }
            }
        }
    }

    /// Adds the model as `placed`, all of it moved by `place`.
    pub(crate) fn add(
        &self,
        placed: &[Placed],
        place: &Affine3x4,
        into: &mut Mesh,
        images: &Textures,
    ) {
        for (root, bones) in placed {
            let root = place.mul(root);
            match self {
                Self::Gun(gun, _) => {
                    let steel = Finish {
                        gloss: GUN_GLOSS,
                        flags: polished(GUN_POLISH),
                        ..Finish::default()
                    };
                    for (i, bone) in shown_bones(&gun.model, bones) {
                        let world = root.mul(&bones.world_mats[i]);
                        add_quads(&bone.quads, &world, &gun.texture, steel, into, images);
                    }
                }
                Self::Item(item) => {
                    for batch in &item.batches {
                        let finish = Finish {
                            tint: batch.tint.map(|v| v.powf(2.2)),
                            flags: if batch.emissive { GLOWS } else { 0 },
                            emission: if batch.emissive { 0.5 } else { 0.0 },
                            ..Finish::default()
                        };
                        add_quads(&batch.quads, &root, &batch.texture, finish, into, images);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "gpu")]
fn add_quads(
    quads: &[BedrockQuad],
    world: &Affine3x4,
    image: &Arc<TexImage>,
    finish: Finish,
    into: &mut Mesh,
    images: &Textures,
) {
    let id = images.number(image);
    for quad in quads {
        add_quad(quad, world, (id, image), finish, into);
    }
}

#[cfg(feature = "gpu")]
fn add_quad(
    quad: &BedrockQuad,
    world: &Affine3x4,
    image: (u32, &TexImage),
    finish: Finish,
    into: &mut Mesh,
) {
    let corners = quad.verts.map(|v| {
        let (x, y, z) = world.apply_point(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
        [x as f32, y as f32, z as f32]
    });
    let across = |to: usize, from: usize| -> [f32; 3] {
        std::array::from_fn(|k| corners[to][k] - corners[from][k])
    };
    let (a, b) = (across(2, 0), across(3, 1));
    let normal = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let [x, y, z] = quad.normal.map(f64::from);
    let (x, y, z) = world.apply_dir(x, y, z);
    let outward = f64::from(normal[0]) * x + f64::from(normal[1]) * y + f64::from(normal[2]) * z;
    let normal = if outward < 0.0 {
        normal.map(|v| -v)
    } else {
        normal
    };
    into.polygon(&corners, &quad.uvs, normal, image, finish);
}

/// A scene with its models loaded and its cameras placed.
pub struct People {
    pub(crate) tiles: Vec<Person>,
    background: BgMode,
    pub(crate) depth: DepthMode,
    pub(crate) view: Option<[f64; 2]>,
    width: u32,
    height: u32,
    columns: u32,
    fps: u32,
    samples: u32,
}

impl People {
    /// Loads every model of `scene` once and fits one camera to all frames of every group.
    pub fn load(scene: &PersonScene, vanilla: Option<&Path>) -> Result<Self, String> {
        let mut models = Models::new(vanilla, scene.game_depth.is_some());
        let mut tiles = Vec::with_capacity(scene.tiles.len());
        let camera = StudioCam::enclosing(&[[0.0; 3]], 0.0, 0.0, scene.width, scene.height, 0);
        for tile in &scene.tiles {
            let (assets, held) = models.dress(tile)?;
            tiles.push(Person {
                label: tile.label.clone(),
                assets,
                held,
                poses: tile.poses(),
                looped: tile.looped,
                light: scene.light,
                camera,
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
            depth: scene.game_depth.map_or(DepthMode::Exact, DepthMode::Game),
            view: scene.view,
            width: scene.width,
            height: scene.height,
            columns: scene.columns,
            fps: scene.fps,
            samples: if scene.smooth { 2 } else { 1 },
        })
    }

    fn sheet(&self, frame: usize, see_through: bool) -> (u32, u32, Vec<u8>) {
        let mut tiles: Vec<(&str, Vec<u8>)> = self
            .tiles
            .par_iter()
            .map_init(
                || {
                    FrameScratch::new(self.width, self.height, self.samples, self.background)
                        .with_depth(self.depth)
                },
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
        let (width, height, pixels) = self.sheet(0, see_through);
        write_image_output(out, width, height, &pixels, see_through).map(|_| ())
    }

    /// Writes all tiles moving together for as long as the longest of them.
    pub fn write_video(&self, out: &Path) -> Result<(), String> {
        let frames = self.tiles.iter().map(|t| t.poses.len()).max().unwrap_or(1);
        let mut sink: Option<VideoSink> = None;
        for start in (0..frames).step_by(FRAMES_AT_ONCE) {
            let sheets: Vec<_> = (start..(start + FRAMES_AT_ONCE).min(frames))
                .into_par_iter()
                .map(|frame| self.sheet(frame, false))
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
