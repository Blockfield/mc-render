//! Studio previews for blocks, multiblock blueprints, and animated Bedrock/TaCZ weapons.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::assets::{
    AssetPack, BakedElement, BakedFace, BakedItem, BakedModel, FACE_DOWN, FACE_EAST, FACE_NORTH,
    FACE_SOUTH, FACE_UP, FACE_WEST, Mips, TexImage, Texel, decode_png,
};
use crate::bedrock::{
    BedrockAnimationSet, BedrockClip, BedrockModel, BedrockPose, BedrockPoseOverrides, BedrockQuad,
    FirstPersonCameraBasis,
};
use crate::depth::{DepthMode, DepthRule, ExactPlane, Painter, UnroundedPlane, WORN_LAYER};
use crate::math::{Aabb, Affine3x4, Mat3, Vec3};
use crate::optics::{self, AimTrack, AttachmentDisplay, Laser, Optics, Part, Viewer};
use crate::player::{
    ArmorRig, HumanoidSlot, PassengerStance, PlayerClip, PlayerPose, PlayerRig, VanillaStance,
    Wearable, default_steve_skin, evaluate_item_holding_pose, evaluate_passenger_pose,
    evaluate_player_pose, evaluate_player_pose_with_stance, fp_from_humanoid_world,
};
use crate::renderer::{Backdrop, Camera, render_rgb_depth_with_backdrop, render_rgb_with_backdrop};
use crate::sky::Environment;
use crate::tacz::{GunState, ScenarioTimeline};
use crate::world::{DisplayEntity, WorldScene, WorldSceneBuilder, parse_block_spec};

const FRAME_CHUNK_SIZE: usize = 24;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneBlueprint {
    #[serde(default)]
    pub blocks: Vec<BlueprintBlock>,
    #[serde(default)]
    pub palette: FxHashMap<String, String>,
    #[serde(default)]
    pub layers: Vec<Vec<String>>,
    #[serde(default)]
    pub floor: Option<BlueprintFloor>,
    #[serde(default)]
    pub scale_ref: bool,
    #[serde(default)]
    pub biome: Option<String>,
    #[serde(default)]
    pub entities: Vec<BlueprintEntity>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlueprintEntity {
    pub geo: String,
    pub texture: String,
    #[serde(default)]
    pub geo_name: Option<String>,
    #[serde(default)]
    pub anim: Option<String>,
    #[serde(default)]
    pub clip: Option<String>,
    #[serde(default)]
    pub time: f64,
    #[serde(default)]
    pub pos: [f64; 3],
    #[serde(default)]
    pub yaw: f64,
    #[serde(default)]
    pub pitch: f64,
    #[serde(default = "default_entity_scale")]
    pub scale: f64,
    #[serde(default)]
    pub hide_bones: Vec<String>,
    #[serde(default)]
    pub show_bones: Vec<String>,
    #[serde(default)]
    pub bone_rot: BTreeMap<String, [f64; 3]>,
    #[serde(default)]
    pub bone_pos: BTreeMap<String, [f64; 3]>,
    #[serde(default)]
    pub emissive_bones: Vec<String>,
    #[serde(default)]
    pub emissive_texture: Option<String>,
}

fn default_entity_scale() -> f64 {
    1.0
}

/// Pre-loaded Bedrock entity ready for depth-occluded compositing inside a voxel scene.
pub struct LoadedSceneEntity {
    pub model: BedrockModel,
    pub texture: Arc<TexImage>,
    pub emissive_texture: Option<Arc<TexImage>>,
    pub emissive_mask: Vec<bool>,
    pub pose: BedrockPose,
    pub root: Affine3x4,
    pub bounds: Option<Aabb>,
}

fn resolve_blueprint_path(raw: &str, base_dir: Option<&Path>) -> std::path::PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() || p.exists() {
        return p.to_path_buf();
    }
    if let Some(dir) = base_dir {
        let joined = dir.join(p);
        if joined.exists() {
            return joined;
        }
    }
    p.to_path_buf()
}

/// Loads all Bedrock entities declared in `blueprint.entities` and evaluates their poses.
pub fn load_blueprint_entities(
    blueprint: &SceneBlueprint,
    base_dir: Option<&Path>,
) -> Result<Vec<LoadedSceneEntity>, String> {
    let mut out = Vec::with_capacity(blueprint.entities.len());
    for ent in &blueprint.entities {
        let geo_path = resolve_blueprint_path(&ent.geo, base_dir);
        let tex_path = resolve_blueprint_path(&ent.texture, base_dir);
        let geo_bytes = std::fs::read(&geo_path)
            .map_err(|e| format!("read scene entity geo {}: {e}", geo_path.display()))?;
        let model = BedrockModel::parse(&geo_bytes, ent.geo_name.as_deref())
            .map_err(|e| format!("scene entity {}: {e}", geo_path.display()))?;
        let tex_bytes = std::fs::read(&tex_path)
            .map_err(|e| format!("read scene entity texture {}: {e}", tex_path.display()))?;
        let texture = decode_png(&tex_bytes)
            .map(Arc::new)
            .ok_or_else(|| format!("invalid PNG scene entity texture: {}", tex_path.display()))?;
        let emissive_texture = if let Some(ref em_raw) = ent.emissive_texture {
            let em_path = resolve_blueprint_path(em_raw, base_dir);
            let em_bytes = std::fs::read(&em_path)
                .map_err(|e| format!("read scene entity emissive {}: {e}", em_path.display()))?;
            Some(
                decode_png(&em_bytes).map(Arc::new).ok_or_else(|| {
                    format!("invalid PNG emissive texture: {}", em_path.display())
                })?,
            )
        } else {
            None
        };
        let anim_set = if let Some(ref anim_raw) = ent.anim {
            let anim_path = resolve_blueprint_path(anim_raw, base_dir);
            let anim_bytes = std::fs::read(&anim_path)
                .map_err(|e| format!("read scene entity anim {}: {e}", anim_path.display()))?;
            Some(BedrockAnimationSet::parse(&anim_bytes)?)
        } else {
            None
        };
        let clip = match (&anim_set, &ent.clip) {
            (Some(set), Some(cname)) => Some(
                set.clips
                    .get(cname)
                    .ok_or_else(|| format!("scene entity clip {cname:?} not found"))?,
            ),
            (Some(set), None) => set.clips.values().next(),
            (None, Some(cname)) => {
                return Err(format!("scene entity clip {cname:?} requires anim"));
            }
            (None, None) => None,
        };

        let mut overrides = BedrockPoseOverrides::default();
        for name in &ent.hide_bones {
            overrides.hide_bones.insert(name.clone());
        }
        for name in &ent.show_bones {
            overrides.show_bones.insert(name.clone());
        }
        for (k, &v) in &ent.bone_rot {
            overrides.bone_rot.insert(k.clone(), v);
        }
        for (k, &v) in &ent.bone_pos {
            overrides.bone_pos.insert(k.clone(), v);
        }
        let mut emissive_set = FxHashSet::default();
        for name in &ent.emissive_bones {
            emissive_set.insert(name.clone());
        }
        let emissive_mask = model.emissive_bone_mask(&emissive_set);

        let mut pose = BedrockPose::default();
        model.evaluate_pose_with_overrides(
            clip,
            ent.time,
            None,
            0.0,
            false,
            Some(&overrides),
            &mut pose,
        );

        let scale = if ent.scale.is_finite() && ent.scale > 0.0 {
            ent.scale
        } else {
            1.0
        };
        let root = Affine3x4::translation(ent.pos[0], ent.pos[1], ent.pos[2])
            .mul(&Affine3x4::from_axis_angle(
                0.0,
                1.0,
                0.0,
                (-ent.yaw).to_radians(),
            ))
            .mul(&Affine3x4::from_axis_angle(
                1.0,
                0.0,
                0.0,
                ent.pitch.to_radians(),
            ))
            .mul(&Affine3x4::scale(scale, scale, scale));
        let bounds = model.bounds(&pose, &root);

        out.push(LoadedSceneEntity {
            model,
            texture,
            emissive_texture,
            emissive_mask,
            pose,
            root,
            bounds,
        });
    }
    Ok(out)
}

#[derive(Debug, Clone, Deserialize)]
pub struct BlueprintBlock {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub id: String,
    #[serde(default)]
    pub props: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BlueprintFloor {
    pub size: i32,
    pub id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BgMode {
    Dark,
    Light,
    Transparent,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeaponView {
    Left,
    Right,
    Front,
    Back,
    Top,
    IsoFl,
    IsoBr,
    Ads,
    FirstPerson,
    ThirdPerson,
    Fp3p,
    Ground,
    Fixed,
    Custom(f64, f64),
}

impl WeaponView {
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "left" => Ok(Self::Left),
            "right" => Ok(Self::Right),
            "front" => Ok(Self::Front),
            "back" | "rear" => Ok(Self::Back),
            "top" => Ok(Self::Top),
            "iso-fl" | "front-3/4" => Ok(Self::IsoFl),
            "iso-br" | "rear-3/4" => Ok(Self::IsoBr),
            "ads" => Ok(Self::Ads),
            "firstperson" | "fp" | "1p" => Ok(Self::FirstPerson),
            "thirdperson" | "3p" | "tp" => Ok(Self::ThirdPerson),
            "fp+3p" | "fp3p" | "both" => Ok(Self::Fp3p),
            "ground" => Ok(Self::Ground),
            "fixed" => Ok(Self::Fixed),
            other => {
                let (yaw, pitch) = parse_view_angles(
                    other,
                    "left, right, front, back, top, iso-fl, iso-br, ads, firstperson, thirdperson, fp+3p, ground, fixed",
                )?;
                Ok(Self::Custom(yaw, pitch))
            }
        }
    }

    pub fn angles_fov_label(self) -> (f64, f64, f64, &'static str) {
        match self {
            Self::Left => (-90.0, 0.0, 34.0, "LEFT"),
            Self::Right => (90.0, 0.0, 34.0, "RIGHT"),
            Self::Front => (0.0, 4.0, 34.0, "FRONT"),
            Self::Back => (180.0, 4.0, 34.0, "BACK"),
            Self::Top => (-90.0, 82.0, 34.0, "TOP"),
            Self::IsoFl => (-52.0, 18.0, 36.0, "FRONT 3/4"),
            Self::IsoBr => (132.0, 20.0, 36.0, "REAR 3/4"),
            Self::Ads => (180.0, 3.0, 28.0, "ADS"),
            Self::FirstPerson => (180.0, 0.0, 70.0, "1ST PERSON"),
            Self::ThirdPerson => (38.0, 14.0, 38.0, "3RD PERSON"),
            Self::Fp3p => (38.0, 14.0, 70.0, "FP + 3P"),
            Self::Ground => (-48.0, 24.0, 36.0, "GROUND"),
            Self::Fixed => (0.0, 0.0, 34.0, "FIXED"),
            Self::Custom(yaw, pitch) => (yaw, pitch, 36.0, "CUSTOM"),
        }
    }
}

/// Seated or standing character mounted onto a vehicle bone or locator.
#[derive(Debug, Clone)]
pub struct PassengerSpec {
    pub target: String,
    pub stance: PassengerStance,
}

/// Parses `<bone_or_locator>[:sit|stand]` into a `PassengerSpec`.
pub fn parse_passenger_spec(spec: &str) -> Result<PassengerSpec, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("empty --passenger target".into());
    }
    if let Some((target, stance_str)) = trimmed.rsplit_once(':') {
        let stance = PassengerStance::parse(stance_str)?;
        let target = target.trim();
        if target.is_empty() {
            return Err(format!("empty --passenger target in {spec:?}"));
        }
        Ok(PassengerSpec {
            target: target.to_owned(),
            stance,
        })
    } else {
        Ok(PassengerSpec {
            target: trimmed.to_owned(),
            stance: PassengerStance::Sit,
        })
    }
}

/// Shared character appearance across `preview-character`, `preview-item`, and `preview-weapon`/`preview-entity`.
#[derive(Clone, Default)]
pub struct CharacterAppearance {
    pub skin: Option<Arc<TexImage>>,
    pub slim: bool,
    pub hide_skin_outer: bool,
    pub keep_skin_outer: bool,
    pub armor_layer1: Option<Arc<TexImage>>,
    pub armor_layer2: Option<Arc<TexImage>>,
    pub wearables: Vec<Arc<Wearable>>,
}

/// Parses the `<yaw>,<pitch>` form of a view; anything else is a misspelt name of one in `known`.
fn parse_view_angles(spec: &str, known: &str) -> Result<(f64, f64), String> {
    if !spec.contains(',') {
        return Err(format!(
            "unknown view {spec:?}: expected {known} or <yaw>,<pitch>"
        ));
    }
    parse_yaw_pitch(spec)
}

pub fn parse_yaw_pitch(spec: &str) -> Result<(f64, f64), String> {
    let Some((y_str, p_str)) = spec.split_once(',') else {
        return Err(format!("expected <yaw>,<pitch>, got {spec:?}"));
    };
    let yaw: f64 = y_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid yaw in {spec:?}"))?;
    let pitch: f64 = p_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid pitch in {spec:?}"))?;
    if !yaw.is_finite() || !pitch.is_finite() {
        return Err(format!("non-finite angle in {spec:?}"));
    }
    Ok((yaw, pitch))
}

pub struct WeaponAttachment {
    pub target: String,
    pub model: BedrockModel,
    pub texture: Arc<TexImage>,
    pub scale: f64,
    pub anchor: [f64; 3],
    display: Option<AttachmentDisplay>,
    zoom: usize,
    optics: Optics,
    stamp: Arc<TexImage>,
}

struct AttachSpec {
    target: String,
    geo: PathBuf,
    texture: PathBuf,
    scale: f64,
    display: Option<PathBuf>,
    zoom: usize,
}

fn parse_attach_spec(spec: &str) -> Result<AttachSpec, String> {
    let malformed = || {
        format!(
            "invalid --attach {spec:?}: expected <bone_or_locator>=<geo.json>:<tex.png>\
             [:scale=1.0][:display=<display.json>][:zoom=<step>]"
        )
    };
    let (target, rest) = spec.split_once('=').ok_or_else(malformed)?;
    if target.trim().is_empty() {
        return Err(format!("empty attachment target in {spec:?}"));
    }
    let mut fields = rest.split(':');
    let (Some(geo), Some(texture)) = (fields.next(), fields.next()) else {
        return Err(malformed());
    };
    let mut parsed = AttachSpec {
        target: target.trim().to_owned(),
        geo: PathBuf::from(geo),
        texture: PathBuf::from(texture),
        scale: 1.0,
        display: None,
        zoom: 0,
    };
    for field in fields {
        match field.split_once('=') {
            Some(("scale", value)) => {
                parsed.scale = value
                    .parse()
                    .map_err(|_| format!("invalid attachment scale {value:?} in {spec:?}"))?;
                if !parsed.scale.is_finite() || parsed.scale <= 0.0 {
                    return Err(format!("attachment scale must be positive in {spec:?}"));
                }
            }
            Some(("display", value)) => parsed.display = Some(PathBuf::from(value)),
            Some(("zoom", value)) => {
                parsed.zoom = value
                    .parse()
                    .map_err(|_| format!("invalid attachment zoom {value:?} in {spec:?}"))?;
            }
            _ => return Err(malformed()),
        }
    }
    Ok(parsed)
}

impl WeaponAttachment {
    /// Reads `<bone>=<geo.json>:<tex.png>[:scale=1.0][:display=<display.json>][:zoom=<step>]`.
    pub fn load(spec: &str) -> Result<Self, String> {
        let read =
            |path: &Path| std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()));
        let spec = parse_attach_spec(spec)?;
        let model = BedrockModel::parse(&read(&spec.geo)?, None)
            .map_err(|e| format!("attachment {}: {e}", spec.geo.display()))?;
        let texture = decode_png(&read(&spec.texture)?)
            .map(Arc::new)
            .ok_or_else(|| format!("invalid PNG texture: {}", spec.texture.display()))?;
        let worn = Self::new(spec.target, model, texture, spec.scale);
        let Some(path) = spec.display else {
            return Ok(worn);
        };
        let display = AttachmentDisplay::parse(&read(&path)?)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(worn.with_display(display, spec.zoom))
    }

    pub fn new(target: String, model: BedrockModel, texture: Arc<TexImage>, scale: f64) -> Self {
        Self {
            anchor: model.mount_anchor(&target),
            optics: Optics::of(&model),
            stamp: Arc::clone(&texture),
            target,
            model,
            texture,
            scale,
            display: None,
            zoom: 0,
        }
    }

    /// Follows the display file of the game at a step of the magnification.
    pub fn with_display(mut self, display: AttachmentDisplay, zoom: usize) -> Self {
        if display.has_lens() {
            self.stamp = optics::solid(&self.texture);
        }
        self.display = Some(display);
        self.zoom = zoom;
        self
    }

    pub fn display(&self) -> Option<&AttachmentDisplay> {
        self.display.as_ref()
    }

    /// Where the attachment sits and how its bones lie; the game keeps reticles for the aiming eye.
    fn placed(
        &self,
        host: &BedrockModel,
        host_pose: &BedrockPose,
        overrides: &BedrockPoseOverrides,
        pose: &mut BedrockPose,
    ) -> Option<Affine3x4> {
        let (mount, true) = host.mount_transform(host_pose, &self.target)? else {
            return None;
        };
        self.model
            .evaluate_pose_with_overrides(None, 0.0, None, 0.0, false, Some(overrides), pose);
        for (visible, part) in pose.visible.iter_mut().zip(&self.optics.parts) {
            *visible &= !matches!(part, Part::Division(_));
        }
        Some(
            mount
                .mul(&Affine3x4::scale(self.scale, self.scale, self.scale))
                .mul(&Affine3x4::translation(
                    -self.anchor[0],
                    -self.anchor[1],
                    -self.anchor[2],
                )),
        )
    }

    /// Where the middle of a lens is, right of and above the eye.
    fn lens_center(
        &self,
        lens: usize,
        assembly: &WeaponAssembly,
        studio: &Studio<'_>,
        root: &Affine3x4,
        scratch: &mut FrameScratch,
    ) -> Option<(f64, f64)> {
        let local_root = self.placed(
            &assembly.model,
            &scratch.pose,
            &studio.cfg.overrides,
            &mut scratch.att_pose,
        )?;
        let bone = &self.optics.oculars[lens].bone;
        let (at, _) = self.model.mount_transform(&scratch.att_pose, bone)?;
        let at = root.mul(&local_root).mul(&at).0;
        let cam = studio.cam;
        let way = Vec3::new(at[3] - cam.eye.x, at[7] - cam.eye.y, at[11] - cam.eye.z);
        Some((way.dot(cam.right), way.dot(cam.up)))
    }

    fn lens(&self) -> Option<&AttachmentDisplay> {
        self.display.as_ref().filter(|display| display.has_lens())
    }
}

pub struct WeaponAssembly {
    pub model: BedrockModel,
    pub texture: Arc<TexImage>,
    pub attachments: Vec<WeaponAttachment>,
}

impl WeaponAssembly {
    pub fn total_cubes(&self) -> usize {
        self.model.total_cubes
            + self
                .attachments
                .iter()
                .map(|a| a.model.total_cubes)
                .sum::<usize>()
    }

    pub fn total_quads(&self) -> usize {
        self.model.total_quads
            + self
                .attachments
                .iter()
                .map(|a| a.model.total_quads)
                .sum::<usize>()
    }

    pub fn bounds_at(&self, clip: Option<&BedrockClip>, time_s: f64) -> Aabb {
        let mut pose = BedrockPose::default();
        let mut att_pose = BedrockPose::default();
        self.model.evaluate_pose(clip, time_s, &mut pose);
        let mut acc = self.model.bounds(&pose, &Affine3x4::IDENTITY);
        for att in &self.attachments {
            let Some(att_root) = att.placed(
                &self.model,
                &pose,
                &BedrockPoseOverrides::default(),
                &mut att_pose,
            ) else {
                continue;
            };
            if let Some(b) = att.model.bounds(&att_pose, &att_root) {
                acc = Some(acc.map_or(b, |cur| cur.union(b)));
            }
        }
        acc.unwrap_or(Aabb::new(-0.5, 0.0, -0.5, 0.5, 0.5, 0.5))
    }

    /// Computes a union bounding box across `samples` frames of `clip` so animations stay steadily framed.
    pub fn animation_bounds(&self, clip: Option<&BedrockClip>) -> Aabb {
        let cfg = WeaponRenderConfig {
            overlay_clip: clip,
            ..WeaponRenderConfig::default()
        };
        self.animation_bounds_with_config(&cfg)
    }

    /// Computes a union bounding box across sampled frames using blended animation config.
    pub fn animation_bounds_with_config(&self, cfg: &WeaponRenderConfig<'_>) -> Aabb {
        let len = cfg.weapon_duration();
        if len <= 1e-6 {
            return self.bounds_at_config(cfg, 0.0);
        }
        let samples = 13usize;
        let mut acc = self.bounds_at_config(cfg, 0.0);
        for i in 1..samples {
            let t = len * (i as f64) / ((samples - 1) as f64);
            acc = acc.union(self.bounds_at_config(cfg, t));
        }
        acc
    }

    /// Computes the world-space weapon bounds at `time_s` using blended animation config.
    pub fn bounds_at_config(&self, cfg: &WeaponRenderConfig<'_>, time_s: f64) -> Aabb {
        let mut pose = BedrockPose::default();
        let mut att_pose = BedrockPose::default();
        cfg.evaluate_weapon_pose(&self.model, time_s, &mut pose);
        let mut acc = self.model.bounds(&pose, &Affine3x4::IDENTITY);
        for att in &self.attachments {
            let Some(att_root) = att.placed(&self.model, &pose, &cfg.overrides, &mut att_pose)
            else {
                continue;
            };
            if let Some(b) = att.model.bounds(&att_pose, &att_root) {
                acc = Some(acc.map_or(b, |cur| cur.union(b)));
            }
        }
        if !cfg.passengers.is_empty() {
            let rig = PlayerRig::with_options(cfg.appearance.slim, false);
            for p in &cfg.passengers {
                if let Some((seat_mat, true)) = self.find_mount_transform(&pose, &p.target, cfg) {
                    let ppose = evaluate_passenger_pose(
                        p.stance,
                        cfg.player_clip,
                        cfg.player_lower_clip,
                        time_s,
                    );
                    let pb = rig.bounds(&ppose).transform(&seat_mat);
                    acc = Some(acc.map_or(pb, |cur| cur.union(pb)));
                }
            }
        }
        acc.unwrap_or(Aabb::new(-0.5, 0.0, -0.5, 0.5, 0.5, 0.5))
    }

    /// Computes framing bounds including optional `--scale-ref` character placed cleanly outside the model.
    pub fn framing_bounds_at_config(
        &self,
        cfg: &WeaponRenderConfig<'_>,
        player_assets: &PlayerRenderAssets,
        time_s: f64,
    ) -> Aabb {
        let model_bounds = self.bounds_at_config(cfg, time_s);
        if cfg.scale_ref {
            let ref_root = scale_ref_root(model_bounds);
            let ref_bounds = player_assets
                .character_bounds(&PlayerPose::default())
                .transform(&ref_root);
            model_bounds.union(ref_bounds)
        } else {
            model_bounds
        }
    }

    /// Computes animation framing bounds including optional `--scale-ref` character.
    pub fn animation_framing_bounds(
        &self,
        cfg: &WeaponRenderConfig<'_>,
        player_assets: &PlayerRenderAssets,
    ) -> Aabb {
        let model_bounds = self.animation_bounds_with_config(cfg);
        if cfg.scale_ref {
            let ref_root = scale_ref_root(model_bounds);
            let ref_bounds = player_assets
                .character_bounds(&PlayerPose::default())
                .transform(&ref_root);
            model_bounds.union(ref_bounds)
        } else {
            model_bounds
        }
    }

    /// Resolves a mount transform on the main model or any visible attachment.
    pub fn find_mount_transform(
        &self,
        pose: &BedrockPose,
        target: &str,
        cfg: &WeaponRenderConfig<'_>,
    ) -> Option<(Affine3x4, bool)> {
        if let Some(found) = self.model.mount_transform(pose, target) {
            return Some(found);
        }
        let mut att_pose = BedrockPose::default();
        for att in &self.attachments {
            let Some(local_root) = att.placed(&self.model, pose, &cfg.overrides, &mut att_pose)
            else {
                continue;
            };
            if let Some((local_mat, local_vis)) = att.model.mount_transform(&att_pose, target) {
                let att_root = local_root;
                return Some((att_root.mul(&local_mat), local_vis));
            }
        }
        None
    }

    /// Evaluates a camera basis from any named bone or locator across main model and attachments.
    pub fn camera_basis_for_target(
        &self,
        pose: &BedrockPose,
        target: &str,
        cfg: &WeaponRenderConfig<'_>,
    ) -> Option<FirstPersonCameraBasis> {
        let shake = self.model.camera_shake_mat3(pose);
        if let Some(basis) =
            self.model
                .camera_basis_for_target(pose, target, &Affine3x4::IDENTITY, shake.as_ref())
        {
            return Some(basis);
        }
        let mut att_pose = BedrockPose::default();
        for att in &self.attachments {
            let Some(att_root) = att.placed(&self.model, pose, &cfg.overrides, &mut att_pose)
            else {
                continue;
            };
            if let Some(basis) =
                att.model
                    .camera_basis_for_target(&att_pose, target, &att_root, shake.as_ref())
            {
                return Some(basis);
            }
        }
        None
    }

    /// Resolves ADS camera basis checking attached scopes (`scope_view` / `iron_view`) before main model.
    pub fn ads_camera_basis(
        &self,
        pose: &BedrockPose,
        cfg: &WeaponRenderConfig<'_>,
    ) -> Option<FirstPersonCameraBasis> {
        let shake = self.model.camera_shake_mat3(pose);
        let mut att_pose = BedrockPose::default();
        for att in &self.attachments {
            let Some(att_root) = att.placed(&self.model, pose, &cfg.overrides, &mut att_pose)
            else {
                continue;
            };
            let view = att
                .display
                .as_ref()
                .map_or_else(|| "scope_view".to_owned(), |d| d.view_bone(att.zoom));
            for candidate in [view.as_str(), "scope_view", "iron_view"] {
                if let Some(basis) = att.model.camera_basis_for_target(
                    &att_pose,
                    candidate,
                    &att_root,
                    shake.as_ref(),
                ) {
                    return Some(basis);
                }
            }
        }
        self.model.first_person_camera(pose, true)
    }

    /// The field of view the game draws the gun with while the player aims through its scope.
    fn ads_fov(&self) -> Option<f64> {
        self.attachments
            .iter()
            .find_map(|att| att.lens()?.fov(att.zoom))
    }

    /// Returns whether this assembly behaves as a standalone vehicle/entity rather than a handheld weapon.
    pub fn is_vehicle_like(&self, cfg: &WeaponRenderConfig<'_>) -> bool {
        let has_hand_mount = self.model.bone_index.contains_key("thirdperson_hand")
            || self.model.locator_index.contains_key("thirdperson_hand");
        !has_hand_mount && (cfg.camera_bone.is_some() || !cfg.passengers.is_empty())
    }

    /// Computes stable 3rd-person player + weapon bounds across the clip duration.
    pub fn thirdperson_bounds(
        &self,
        cfg: &WeaponRenderConfig<'_>,
        rig: &PlayerRig,
        duration_s: f64,
    ) -> Aabb {
        let player_assets = cfg.build_player_assets();
        if self.is_vehicle_like(cfg) {
            return self.animation_framing_bounds(cfg, &player_assets);
        }
        let samples = if duration_s > 1e-6 { 13usize } else { 1usize };
        let mut acc = rig.bounds(&cfg.evaluate_player_pose_3p(0.0));
        let mut pose = BedrockPose::default();
        let mut att_pose = BedrockPose::default();
        for i in 0..samples {
            let t = if samples <= 1 {
                0.0
            } else {
                duration_s * (i as f64) / ((samples - 1) as f64)
            };
            let player_pose = cfg.evaluate_player_pose_3p(t);
            acc = acc.union(rig.bounds(&player_pose));
            for w in &player_assets.wearables {
                if let Some(wb) = w.bounds(&player_pose) {
                    acc = acc.union(wb);
                }
            }
            cfg.evaluate_weapon_pose_3p(&self.model, t, &mut pose);
            let weapon_root =
                thirdperson_weapon_root(&self.model, &pose, &player_pose, cfg.tp_scale);
            if let Some(wb) = self.model.bounds(&pose, &weapon_root) {
                acc = acc.union(wb);
            }
            for att in &self.attachments {
                let Some(local_root) =
                    att.placed(&self.model, &pose, &cfg.overrides, &mut att_pose)
                else {
                    continue;
                };
                let att_root = weapon_root.mul(&local_root);
                if let Some(ab) = att.model.bounds(&att_pose, &att_root) {
                    acc = acc.union(ab);
                }
            }
        }
        acc
    }
}

fn scale_ref_root(model_bounds: Aabb) -> Affine3x4 {
    let ref_x = model_bounds.max_x + 1.3;
    let ref_z = (model_bounds.min_z + model_bounds.max_z) * 0.5;
    Affine3x4::translation(ref_x, 0.0, ref_z)
}

/// Configuration for Bedrock weapon/entity rendering including additive tracks, FP hands,
/// 3P player rig, armor/wearables, bone overrides, emissives, passengers, floor, and scale ref.
#[derive(Clone)]
pub struct WeaponRenderConfig<'a> {
    pub base_clip: Option<&'a BedrockClip>,
    pub overlay_clip: Option<&'a BedrockClip>,
    pub additive: bool,
    pub hands: bool,
    pub skin: Option<Arc<TexImage>>,
    pub fov: Option<f64>,
    pub player_clip: Option<&'a PlayerClip>,
    pub player_lower_clip: Option<&'a PlayerClip>,
    pub tp_scale: f64,
    pub overrides: BedrockPoseOverrides,
    pub emissive_bones: FxHashSet<String>,
    pub emissive_texture: Option<Arc<TexImage>>,
    pub camera_bone: Option<String>,
    pub passengers: Vec<PassengerSpec>,
    pub floor: bool,
    pub scale_ref: bool,
    pub appearance: CharacterAppearance,
    pub gun_state: Option<GunState>,
    pub stance: Option<VanillaStance>,
    pub scenario: Option<Arc<ScenarioTimeline>>,
    /// How the shooter aims while the clip holds the way of the gun to the eye.
    pub aim: Option<AimTrack>,
    /// Seconds of video to render instead of one pass of the clip.
    pub duration: Option<f64>,
}

impl Default for WeaponRenderConfig<'_> {
    fn default() -> Self {
        Self {
            base_clip: None,
            overlay_clip: None,
            additive: false,
            hands: false,
            skin: None,
            fov: None,
            player_clip: None,
            player_lower_clip: None,
            tp_scale: 0.75,
            overrides: BedrockPoseOverrides::default(),
            emissive_bones: FxHashSet::default(),
            emissive_texture: None,
            camera_bone: None,
            passengers: Vec::new(),
            floor: false,
            scale_ref: false,
            appearance: CharacterAppearance::default(),
            gun_state: None,
            stance: None,
            scenario: None,
            aim: None,
            duration: None,
        }
    }
}

impl WeaponRenderConfig<'_> {
    /// Returns the primary weapon animation duration in seconds.
    pub fn weapon_duration(&self) -> f64 {
        if let Some(ref sc) = self.scenario {
            return sc.duration;
        }
        let base_len = self.base_clip.map_or(0.0, |c| c.length);
        let overlay_len = self.overlay_clip.map_or(0.0, |c| c.length);
        base_len.max(overlay_len)
    }

    /// Returns the combined animation duration across weapon and 3rd-person player clips.
    pub fn effective_duration(&self) -> f64 {
        if let Some(ref sc) = self.scenario {
            return sc.duration;
        }
        let player_len = self.player_clip.map_or(0.0, |c| c.length);
        self.weapon_duration().max(player_len)
    }

    /// Whether `view` shows the player who holds the weapon: always in third person, and from any
    /// other outside angle once a player clip or stance is given.
    pub fn shows_person(&self, view: WeaponView) -> bool {
        match view {
            WeaponView::ThirdPerson | WeaponView::Fp3p => true,
            WeaponView::Ads | WeaponView::FirstPerson | WeaponView::Ground | WeaponView::Fixed => {
                false
            }
            _ => {
                self.passengers.is_empty() && (self.player_clip.is_some() || self.stance.is_some())
            }
        }
    }

    /// Returns whether any weapon or player animation clip is configured.
    pub fn has_any_clip(&self) -> bool {
        self.scenario.is_some()
            || self.base_clip.is_some()
            || self.overlay_clip.is_some()
            || self.player_clip.is_some()
    }

    /// Resolves `PlayerRenderAssets` merging `appearance` and legacy `skin` fields.
    pub fn build_player_assets(&self) -> PlayerRenderAssets {
        let mut app = self.appearance.clone();
        if app.skin.is_none() {
            app.skin = self.skin.clone();
        }
        PlayerRenderAssets::from_appearance(&app)
    }

    /// Evaluates the 3rd-person player pose at `time_s`, using scenario timeline or stance if set.
    pub fn evaluate_player_pose_3p(&self, time_s: f64) -> PlayerPose {
        if let Some(ref sc) = self.scenario {
            return sc.frame_at(time_s).player_pose;
        }
        if let Some(stance) = self.stance {
            return evaluate_player_pose_with_stance(
                stance,
                self.player_clip,
                self.player_lower_clip,
                time_s,
            );
        }
        evaluate_player_pose(self.player_clip, self.player_lower_clip, time_s)
    }

    /// Evaluates the weapon pose with base + overlay track blending, scenario state machine, and TaCZ visibility rules.
    pub fn evaluate_weapon_pose(&self, model: &BedrockModel, time_s: f64, out: &mut BedrockPose) {
        if let Some(ref sc) = self.scenario {
            let frame = sc.frame_at(time_s);
            model.evaluate_pose_from_samples(&frame.fp_samples, false, Some(&self.overrides), out);
            frame
                .gun_state
                .apply_visibility(model, &self.overrides, out);
            return;
        }
        if self.base_clip.is_some() {
            model.evaluate_pose_with_overrides(
                self.base_clip,
                time_s,
                self.overlay_clip,
                time_s,
                self.additive,
                Some(&self.overrides),
                out,
            );
        } else {
            model.evaluate_pose_with_overrides(
                self.overlay_clip,
                time_s,
                None,
                0.0,
                false,
                Some(&self.overrides),
                out,
            );
        }
        if let Some(gs) = self.gun_state {
            gs.apply_visibility(model, &self.overrides, out);
        }
    }

    /// Evaluates the 3rd-person weapon pose keeping root locked to the hand while animating sub-parts.
    pub fn evaluate_weapon_pose_3p(
        &self,
        model: &BedrockModel,
        time_s: f64,
        out: &mut BedrockPose,
    ) {
        if let Some(ref sc) = self.scenario {
            let frame = sc.frame_at(time_s);
            model.evaluate_pose_from_samples(&frame.fp_samples, true, Some(&self.overrides), out);
            frame
                .gun_state
                .apply_visibility(model, &self.overrides, out);
            return;
        }
        if self.base_clip.is_some() {
            model.evaluate_pose_third_person_with_overrides(
                self.base_clip,
                time_s,
                self.overlay_clip,
                time_s,
                self.additive,
                Some(&self.overrides),
                out,
            );
        } else {
            model.evaluate_pose_third_person_with_overrides(
                self.overlay_clip,
                time_s,
                None,
                0.0,
                false,
                Some(&self.overrides),
                out,
            );
        }
        if let Some(gs) = self.gun_state {
            gs.apply_visibility(model, &self.overrides, out);
        }
    }
}

/// Pre-built player geometry, skin, vanilla armor layers, and 3D wearables shared across frames.
pub struct PlayerRenderAssets {
    pub rig: PlayerRig,
    pub armor_rig: ArmorRig,
    pub skin: Arc<TexImage>,
    pub armor_layer1: Option<Arc<TexImage>>,
    pub armor_layer2: Option<Arc<TexImage>>,
    pub wearables: Vec<Arc<Wearable>>,
    pub suppress_fp_right_armor: bool,
    pub suppress_fp_left_armor: bool,
}

impl PlayerRenderAssets {
    /// Builds player rig geometry and resolves the skin texture (custom PNG or procedural Steve).
    pub fn from_skin(skin: Option<Arc<TexImage>>) -> Self {
        Self::from_appearance(&CharacterAppearance {
            skin,
            ..CharacterAppearance::default()
        })
    }

    /// Builds player rig, vanilla armor rig, and 3D wearables from `appearance`.
    pub fn from_appearance(app: &CharacterAppearance) -> Self {
        let include_overlays = if app.hide_skin_outer {
            false
        } else if !app.wearables.is_empty() {
            app.keep_skin_outer
        } else {
            true
        };
        let resolved = app.skin.clone().unwrap_or_else(default_steve_skin);
        let suppress_fp_right_armor = app.wearables.iter().any(|w| w.has_right_arm);
        let suppress_fp_left_armor = app.wearables.iter().any(|w| w.has_left_arm);
        Self {
            rig: PlayerRig::with_options(app.slim, include_overlays),
            armor_rig: ArmorRig::new(),
            skin: resolved,
            armor_layer1: app.armor_layer1.clone(),
            armor_layer2: app.armor_layer2.clone(),
            wearables: app.wearables.clone(),
            suppress_fp_right_armor,
            suppress_fp_left_armor,
        }
    }

    /// The skin parts the game draws in `pose`: it hides the straight limbs under a bent uniform.
    pub fn visible_skin(&self, pose: &PlayerPose) -> Vec<(&[BedrockQuad], Affine3x4)> {
        let bent = !pose.bends.straight() && self.wearables.iter().any(|w| w.jointed);
        let shown = if bent { 2 } else { 6 };
        self.rig.posed_parts(pose).into_iter().take(shown).collect()
    }

    /// Computes world-space bounds covering the character skin, armor, and all 3D wearables.
    pub fn character_bounds(&self, pose: &PlayerPose) -> Aabb {
        let mut acc = self.rig.bounds(pose);
        if self.armor_layer1.is_some() || self.armor_layer2.is_some() {
            acc = Aabb::new(
                acc.min_x - 0.08,
                acc.min_y - 0.04,
                acc.min_z - 0.08,
                acc.max_x + 0.08,
                acc.max_y + 0.10,
                acc.max_z + 0.08,
            );
        }
        for w in &self.wearables {
            if let Some(wb) = w.bounds(pose) {
                acc = acc.union(wb);
            }
        }
        acc
    }
}

pub(crate) fn thirdperson_weapon_root(
    model: &BedrockModel,
    pose: &BedrockPose,
    player_pose: &crate::player::PlayerPose,
    tp_scale: f64,
) -> Affine3x4 {
    let tp_inv = model
        .thirdperson_hand_transform(pose)
        .and_then(|m| m.invert())
        .unwrap_or(Affine3x4::IDENTITY);
    let weapon_in_hand = Affine3x4::scale(tp_scale, tp_scale, tp_scale).mul(&tp_inv);
    player_pose.right_hand_item_mount.mul(&weapon_in_hand)
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchMetrics {
    pub cube_count: usize,
    pub quad_count: usize,
    pub width: u32,
    pub height: u32,
    pub ssaa: u32,
    pub fps: u32,
    pub frames: usize,
    pub total_ms: f64,
    pub ms_per_frame: f64,
    pub effective_fps: f64,
    pub peak_rss_kb: u64,
}

/// What every part of one picture is drawn with.
#[derive(Clone, Copy)]
struct Studio<'a> {
    cfg: &'a WeaponRenderConfig<'a>,
    cam: &'a StudioCam,
    lights: &'a StudioLights,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StudioCam {
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    half_w: f64,
    half_h: f64,
    ortho: bool,
}

impl StudioCam {
    pub(crate) fn from_bounds(
        bounds: Aabb,
        yaw_deg: f64,
        pitch_deg: f64,
        fov_deg: f64,
        width: u32,
        height: u32,
        margin: f64,
    ) -> Self {
        let cam = auto_frame_camera(bounds, yaw_deg, pitch_deg, fov_deg, width, height, margin);
        Self::from_camera(cam)
    }

    /// The nearest camera with this direction that has every point in the picture, below the
    /// top `headroom` pixels.
    pub(crate) fn enclosing(
        points: &[[f64; 3]],
        yaw: f64,
        pitch: f64,
        width: u32,
        height: u32,
        headroom: u32,
    ) -> Self {
        const MARGIN: f64 = 0.06;
        const FIELD_OF_VIEW: f64 = 30.0;
        let mut cam = Self::from_camera(Camera {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw,
            pitch: pitch.clamp(-89.0, 89.0),
            fov: FIELD_OF_VIEW,
            width,
            height,
            night_vision: false,
            view_distance: None,
        });
        let (wide, low) = (cam.half_w * (1.0 - MARGIN), cam.half_h * (1.0 - MARGIN));
        let covered = 2.0 * f64::from(headroom) / f64::from(height);
        let high = cam.half_h * (1.0 - covered.max(MARGIN));
        let mut edges = [f64::NEG_INFINITY; 4];
        for &[x, y, z] in points {
            let at = |axis: Vec3| x * axis.x + y * axis.y + z * axis.z;
            let (across, up, away) = (at(cam.right), at(cam.up), at(cam.forward));
            for (edge, reach) in edges.iter_mut().zip([
                across - wide * away,
                -across - wide * away,
                up - high * away,
                -up - low * away,
            ]) {
                *edge = edge.max(reach);
            }
        }
        let [right, left, top, bottom] = edges;
        let back = ((right + left) / (2.0 * wide)).max((top + bottom) / (high + low));
        let across = (right - left) / 2.0;
        let up = (top - bottom + (low - high) * back) / 2.0;
        let place = |r: f64, u: f64, f: f64| across * r + up * u - back * f;
        cam.eye = Vec3::new(
            place(cam.right.x, cam.up.x, cam.forward.x),
            place(cam.right.y, cam.up.y, cam.forward.y),
            place(cam.right.z, cam.up.z, cam.forward.z),
        );
        cam
    }

    /// A camera `distance` blocks in front of `points` with pixels of `pixel` blocks a block away,
    /// and the smallest picture that shows them all.
    pub(crate) fn watching(
        points: &[[f64; 3]],
        yaw: f64,
        pitch: f64,
        distance: f64,
        pixel: f64,
    ) -> (Self, [u32; 2]) {
        const EDGE: f64 = 4.0;
        let mut cam = Self::enclosing(points, yaw, pitch, 1, 1, 0);
        let along = |axis: Vec3| {
            let mut ends = [f64::INFINITY, f64::NEG_INFINITY];
            for [x, y, z] in points {
                let at = x * axis.x + y * axis.y + z * axis.z;
                ends = [ends[0].min(at), ends[1].max(at)];
            }
            ends
        };
        let [across, up, away] = [cam.right, cam.up, cam.forward].map(along);
        let (middle_across, middle_up) = (
            f64::midpoint(across[0], across[1]),
            f64::midpoint(up[0], up[1]),
        );
        let near = away[0] - distance;
        let place = |r: f64, u: f64, f: f64| middle_across * r + middle_up * u + near * f;
        cam.eye = Vec3::new(
            place(cam.right.x, cam.up.x, cam.forward.x),
            place(cam.right.y, cam.up.y, cam.forward.y),
            place(cam.right.z, cam.up.z, cam.forward.z),
        );
        let side = |[low, high]: [f64; 2]| ((high - low) / (distance * pixel) + EDGE).ceil();
        let (wide, high) = (side(across), side(up));
        (cam.half_w, cam.half_h) = (wide * pixel / 2.0, high * pixel / 2.0);
        (cam, [wide as u32, high as u32])
    }

    pub(crate) fn moved_back(mut self, blocks: f64) -> Self {
        self.eye = Vec3::new(
            self.eye.x - self.forward.x * blocks,
            self.eye.y - self.forward.y * blocks,
            self.eye.z - self.forward.z * blocks,
        );
        self
    }

    pub(crate) fn from_camera(c: Camera) -> Self {
        let yaw = c.yaw.to_radians();
        let pitch = c.pitch.to_radians();
        let cos_p = pitch.cos();
        let forward = Vec3::new(-yaw.sin() * cos_p, -pitch.sin(), yaw.cos() * cos_p);
        let right = Vec3::new(-yaw.cos(), 0.0, -yaw.sin());
        let up = Vec3::new(
            right.y * forward.z - right.z * forward.y,
            right.z * forward.x - right.x * forward.z,
            right.x * forward.y - right.y * forward.x,
        );
        let aspect = f64::from(c.width.max(1)) / f64::from(c.height.max(1));
        let half_h = (c.fov.to_radians() * 0.5).tan();
        Self {
            eye: Vec3::new(c.x, c.y, c.z),
            forward,
            right,
            up,
            half_w: half_h * aspect,
            half_h,
            ortho: false,
        }
    }

    fn from_basis(
        eye: [f64; 3],
        right: [f64; 3],
        up: [f64; 3],
        forward: [f64; 3],
        fov_deg: f64,
        width: u32,
        height: u32,
    ) -> Self {
        let aspect = f64::from(width.max(1)) / f64::from(height.max(1));
        let half_h = (fov_deg.clamp(10.0, 150.0).to_radians() * 0.5).tan();
        Self {
            eye: Vec3::new(eye[0], eye[1], eye[2]),
            forward: Vec3::new(forward[0], forward[1], forward[2]),
            right: Vec3::new(right[0], right[1], right[2]),
            up: Vec3::new(up[0], up[1], up[2]),
            half_w: half_h * aspect,
            half_h,
            ortho: false,
        }
    }

    fn ortho_gui(half_extent: f64, width: u32, height: u32) -> Self {
        let aspect = f64::from(width.max(1)) / f64::from(height.max(1));
        let (half_w, half_h) = if aspect >= 1.0 {
            (half_extent * aspect, half_extent)
        } else {
            (half_extent, half_extent / aspect.max(1e-6))
        };
        Self {
            eye: Vec3::new(0.0, 0.0, 4.0),
            forward: Vec3::new(0.0, 0.0, -1.0),
            right: Vec3::new(1.0, 0.0, 0.0),
            up: Vec3::new(0.0, 1.0, 0.0),
            half_w,
            half_h,
            ortho: true,
        }
    }
}

/// Auto-frames a camera looking at `bounds` from `(yaw_deg, pitch_deg)` with fractional `margin`.
pub fn auto_frame_camera(
    bounds: Aabb,
    yaw_deg: f64,
    pitch_deg: f64,
    fov_deg: f64,
    width: u32,
    height: u32,
    margin: f64,
) -> Camera {
    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.clamp(-89.0, 89.0).to_radians();
    let cos_p = pitch.cos();
    let forward = Vec3::new(-yaw.sin() * cos_p, -pitch.sin(), yaw.cos() * cos_p);
    let right = Vec3::new(-yaw.cos(), 0.0, -yaw.sin());
    let up = Vec3::new(
        right.y * forward.z - right.z * forward.y,
        right.z * forward.x - right.x * forward.z,
        right.x * forward.y - right.y * forward.x,
    );

    let cx = (bounds.min_x + bounds.max_x) * 0.5;
    let cy = (bounds.min_y + bounds.max_y) * 0.5;
    let cz = (bounds.min_z + bounds.max_z) * 0.5;

    let aspect = f64::from(width.max(1)) / f64::from(height.max(1));
    let half_h = (fov_deg.to_radians() * 0.5).tan();
    let half_w = half_h * aspect;
    let fill = (1.0 - margin.clamp(0.02, 0.45)).max(0.2);

    let xs = [bounds.min_x, bounds.max_x];
    let ys = [bounds.min_y, bounds.max_y];
    let zs = [bounds.min_z, bounds.max_z];
    let mut dist = 0.25f64;
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let dx = x - cx;
                let dy = y - cy;
                let dz = z - cz;
                let rx = (dx * right.x + dy * right.y + dz * right.z).abs();
                let ry = (dx * up.x + dy * up.y + dz * up.z).abs();
                let rz = dx * forward.x + dy * forward.y + dz * forward.z;
                let req_x = rx / (half_w * fill) - rz;
                let req_y = ry / (half_h * fill) - rz;
                let req_near = 0.25 - rz;
                dist = dist.max(req_x).max(req_y).max(req_near);
            }
        }
    }

    Camera {
        x: cx - forward.x * dist,
        y: cy - forward.y * dist,
        z: cz - forward.z * dist,
        yaw: yaw_deg,
        pitch: pitch_deg.clamp(-89.0, 89.0),
        fov: fov_deg,
        width,
        height,
        night_vision: false,
        view_distance: Some(32),
    }
}

pub fn build_block_preview_scene(
    assets: Option<&AssetPack>,
    block_spec: &str,
    variants: bool,
    scale_ref: bool,
) -> Result<(WorldScene, Aabb), String> {
    let (block_id, base_props) = parse_block_spec(block_spec)?;
    let mut builder = WorldSceneBuilder::new(assets);
    builder.set_full_sky_light(true);

    if variants {
        let states = assets
            .map(|ap| ap.blockstate_variants(&block_id, 16))
            .unwrap_or_else(|| vec![base_props.clone()]);
        let count = states.len().max(1);
        let cols = (count as f64).sqrt().ceil() as i32;
        for (idx, mut props) in states.into_iter().enumerate() {
            for (k, v) in &base_props {
                props.entry(k.clone()).or_insert_with(|| v.clone());
            }
            let col = (idx as i32) % cols;
            let row = (idx as i32) / cols;
            builder.set_block(col * 2, 0, row * 2, &block_id, &props);
        }
    } else {
        builder.set_block(0, 0, 0, &block_id, &base_props);
    }

    let mut frame_bounds = builder.block_bounds().unwrap_or(Aabb::UNIT);
    if scale_ref {
        let ref_bounds = add_scale_ref_and_grid(&mut builder, frame_bounds, 0.0);
        frame_bounds = frame_bounds.union(ref_bounds);
    }
    Ok((builder.finish(), frame_bounds))
}

pub fn build_scene_blueprint(
    assets: Option<&AssetPack>,
    blueprint: &SceneBlueprint,
    cli_scale_ref: bool,
) -> Result<(WorldScene, Aabb), String> {
    let mut builder = WorldSceneBuilder::new(assets);
    builder.set_full_sky_light(true);
    if let Some(biome) = &blueprint.biome {
        builder.set_default_biome(biome);
    }

    for b in &blueprint.blocks {
        let (id, mut props) = parse_block_spec(&b.id)?;
        for (k, v) in &b.props {
            props.insert(k.clone(), v.clone());
        }
        builder.set_block(b.x, b.y, b.z, &id, &props);
    }

    for (y_idx, layer) in blueprint.layers.iter().enumerate() {
        let y = y_idx as i32;
        for (z_idx, row) in layer.iter().enumerate() {
            let z = z_idx as i32;
            for (x_idx, ch) in row.chars().enumerate() {
                let key = ch.to_string();
                let Some(spec) = blueprint.palette.get(&key) else {
                    continue;
                };
                if spec.trim().is_empty() || spec == "minecraft:air" || spec == "air" {
                    continue;
                }
                builder.set_block_spec(x_idx as i32, y, z, spec)?;
            }
        }
    }

    let mut frame_bounds = builder.block_bounds().unwrap_or(Aabb::UNIT);
    let base_y = frame_bounds.min_y.floor() as i32;

    if let Some(floor) = &blueprint.floor
        && floor.size > 0
    {
        let (fid, fprops) = parse_block_spec(&floor.id)?;
        let cx = ((frame_bounds.min_x + frame_bounds.max_x) * 0.5).floor() as i32;
        let cz = ((frame_bounds.min_z + frame_bounds.max_z) * 0.5).floor() as i32;
        let half = floor.size / 2;
        let x0 = cx - half;
        let z0 = cz - half;
        let fy = base_y - 1;
        for dz in 0..floor.size {
            for dx in 0..floor.size {
                builder.set_block(x0 + dx, fy, z0 + dz, &fid, &fprops);
            }
        }
    }

    if cli_scale_ref || blueprint.scale_ref {
        let ref_bounds = add_scale_ref_and_grid(&mut builder, frame_bounds, f64::from(base_y));
        frame_bounds = frame_bounds.union(ref_bounds);
    }

    Ok((builder.finish(), frame_bounds))
}

fn solid_tex(r: u8, g: u8, b: u8) -> Arc<TexImage> {
    Arc::new(TexImage {
        w: 1,
        h: 1,
        pix: vec![Texel { r, g, b, a: 255 }],
        has_transparent: false,
        has_translucent: false,
        mips: Mips::default(),
    })
}

fn studio_grid_tex() -> Arc<TexImage> {
    let size = 32usize;
    let mut pix = Vec::with_capacity(size * size);
    for y in 0..size {
        for x in 0..size {
            let is_edge = x == 0 || y == 0;
            let is_mid = x == size / 2 || y == size / 2;
            let v = if is_edge {
                182
            } else if is_mid {
                206
            } else {
                222
            };
            pix.push(Texel {
                r: v,
                g: v + 2,
                b: v + 5,
                a: 255,
            });
        }
    }
    Arc::new(TexImage {
        w: size,
        h: size,
        pix,
        has_transparent: false,
        has_translucent: false,
        mips: Mips::default(),
    })
}

fn box_element(
    min: [f64; 3],
    max: [f64; 3],
    tex: &Arc<TexImage>,
    u_scale: f32,
    v_scale: f32,
) -> BakedElement {
    let face = BakedFace {
        present: true,
        tex: Some(Arc::clone(tex)),
        u0: 0.0,
        v0: 0.0,
        u1: u_scale,
        v1: v_scale,
        uv_rot: 0,
        tint: [1.0, 1.0, 1.0],
        tint_index: None,
        tint_kind: crate::assets::TintKind::None,
        shade: true,
        translucent: false,
        emissive: false,
        cullface: None,
    };
    let box_aabb = Aabb::new(min[0], min[1], min[2], max[0], max[1], max[2]);
    BakedElement {
        box_aabb,
        has_rot: false,
        inv_mat: Affine3x4::IDENTITY,
        fwd_rot: Mat3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        bounds: box_aabb,
        single_sided: false,
        faces: [
            face.clone(),
            face.clone(),
            face.clone(),
            face.clone(),
            face.clone(),
            face,
        ],
    }
}

fn plain_baked_model(elements: Vec<BakedElement>) -> Arc<BakedModel> {
    Arc::new(BakedModel {
        elements,
        tris: Vec::new(),
        invisible: false,
        full_opaque: false,
        occludes: false,
        is_full_cube: false,
        transparent: false,
        is_water: false,
        cull_same_neighbor: false,
        cullface_dirs: 0,
        fusion_unresolved: false,
        light_level: 0,
    })
}

fn add_scale_ref_and_grid(
    builder: &mut WorldSceneBuilder<'_>,
    asset_bounds: Aabb,
    floor_y: f64,
) -> Aabb {
    let body_tex = solid_tex(132, 138, 146);
    let head_tex = solid_tex(148, 154, 162);
    let leg_tex = solid_tex(116, 122, 130);

    let px = asset_bounds.max_x + 0.85;
    let pz = asset_bounds.max_z + 0.55;
    let elements = vec![
        box_element([-0.24, 0.0, -0.12], [-0.02, 0.70, 0.12], &leg_tex, 1.0, 1.0),
        box_element([0.02, 0.0, -0.12], [0.24, 0.70, 0.12], &leg_tex, 1.0, 1.0),
        box_element(
            [-0.25, 0.70, -0.13],
            [0.25, 1.35, 0.13],
            &body_tex,
            1.0,
            1.0,
        ),
        box_element(
            [-0.46, 0.72, -0.11],
            [-0.26, 1.35, 0.11],
            &body_tex,
            1.0,
            1.0,
        ),
        box_element([0.26, 0.72, -0.11], [0.46, 1.35, 0.11], &body_tex, 1.0, 1.0),
        box_element(
            [-0.22, 1.35, -0.22],
            [0.22, 1.80, 0.22],
            &head_tex,
            1.0,
            1.0,
        ),
    ];
    let player_model = plain_baked_model(elements);
    if let Some(de) = DisplayEntity::fixed(
        Affine3x4::translation(px, floor_y, pz),
        Some(player_model),
        Texel {
            r: 132,
            g: 138,
            b: 146,
            a: 255,
        },
        Some((15, 0)),
    ) {
        builder.add_display(de);
    }

    let union_bounds = asset_bounds.union(Aabb::new(
        px - 0.46,
        floor_y,
        pz - 0.22,
        px + 0.46,
        floor_y + 1.80,
        pz + 0.22,
    ));
    let gx0 = (union_bounds.min_x.floor() as i32) - 2;
    let gx1 = (union_bounds.max_x.ceil() as i32) + 2;
    let gz0 = (union_bounds.min_z.floor() as i32) - 2;
    let gz1 = (union_bounds.max_z.ceil() as i32) + 2;
    let grid_tex = studio_grid_tex();
    let tile_model = plain_baked_model(vec![box_element(
        [0.0, -0.02, 0.0],
        [1.0, 0.0, 1.0],
        &grid_tex,
        1.0,
        1.0,
    )]);
    for gz in gz0..gz1 {
        for gx in gx0..gx1 {
            if let Some(de) = DisplayEntity::fixed(
                Affine3x4::translation(f64::from(gx), floor_y, f64::from(gz)),
                Some(Arc::clone(&tile_model)),
                Texel {
                    r: 220,
                    g: 222,
                    b: 226,
                    a: 255,
                },
                Some((15, 0)),
            ) {
                builder.add_display(de);
            }
        }
    }

    Aabb::new(
        px - 0.46,
        floor_y,
        pz - 0.22,
        px + 0.46,
        floor_y + 1.80,
        pz + 0.22,
    )
}

/// Renders a single voxel scene frame with depth-occluded Bedrock entities composited on top.
pub fn render_scene_frame_with_entities(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    entities: &[LoadedSceneEntity],
    cam: Camera,
    backdrop: Backdrop,
) -> (Camera, Vec<u8>) {
    if entities.is_empty() {
        return render_rgb_with_backdrop(scene, assets, cam, Environment::default(), backdrop);
    }
    let (norm, rgb, depth) =
        render_rgb_depth_with_backdrop(scene, assets, cam, Environment::default(), backdrop);
    let mut scratch = FrameScratch::new(norm.width, norm.height, 1, BgMode::Dark);
    for (dst, src) in scratch.color.iter_mut().zip(rgb.as_chunks::<3>().0.iter()) {
        *dst = [src[0], src[1], src[2], 255];
    }
    scratch.depth.copy_from_slice(&depth);
    let scam = StudioCam::from_camera(norm);
    let lights = StudioLights::for_camera(&scam);
    for ent in entities {
        let em_tex = ent.emissive_texture.as_ref();
        for (bone_idx, bone) in ent.model.bones.iter().enumerate() {
            if !ent.pose.visible[bone_idx] || bone.quads.is_empty() {
                continue;
            }
            let mat = ent.root.mul(&ent.pose.world_mats[bone_idx]);
            let emissive = ent.emissive_mask.get(bone_idx).copied().unwrap_or(false);
            MeshRenderer::rasterize_bone_quads_ex(
                &bone.quads,
                &mat,
                &ent.texture,
                &scam,
                &lights,
                emissive,
                em_tex,
                [1.0, 1.0, 1.0],
                &mut scratch,
            );
        }
    }
    MeshRenderer::flush_translucent(&mut scratch);
    let mut out = Vec::new();
    scratch.downsample_rgb(&mut out);
    (norm, out)
}

pub fn render_scene_contact_sheet(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    bounds: Aabb,
    tile_w: u32,
    tile_h: u32,
    backdrop: Backdrop,
) -> (u32, u32, Vec<u8>) {
    render_scene_contact_sheet_with_entities(scene, assets, &[], bounds, tile_w, tile_h, backdrop)
}

/// Renders a 4-view studio contact sheet of a voxel scene plus any composited Bedrock entities.
pub fn render_scene_contact_sheet_with_entities(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    entities: &[LoadedSceneEntity],
    bounds: Aabb,
    tile_w: u32,
    tile_h: u32,
    backdrop: Backdrop,
) -> (u32, u32, Vec<u8>) {
    let views: [(&str, f64, f64); 4] = [
        ("FRONT-RIGHT 3/4", 135.0, 26.0),
        ("BACK-LEFT 3/4", -45.0, 26.0),
        ("SIDE", 90.0, 8.0),
        ("TOP-DOWN 3/4", 135.0, 62.0),
    ];
    let tiles: Vec<(&str, Vec<u8>)> = views
        .par_iter()
        .map(|&(label, yaw, pitch)| {
            let cam = auto_frame_camera(bounds, yaw, pitch, 36.0, tile_w, tile_h, 0.14);
            let (_, rgb) = render_scene_frame_with_entities(scene, assets, entities, cam, backdrop);
            (label, rgb)
        })
        .collect();
    let border = if backdrop == Backdrop::Studio {
        [182, 190, 200]
    } else {
        [44, 52, 66]
    };
    compose_contact_sheet_rgb(&tiles, tile_w, tile_h, 2, border)
}

#[allow(clippy::too_many_arguments)]
pub fn render_scene_turntable(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    bounds: Aabb,
    width: u32,
    height: u32,
    frames: usize,
    fps: u32,
    backdrop: Backdrop,
    out_path: &Path,
) -> Result<(), String> {
    render_scene_turntable_with_entities(
        scene,
        assets,
        &[],
        bounds,
        width,
        height,
        frames,
        fps,
        backdrop,
        out_path,
    )
}

/// Renders a 360-degree turntable video of a voxel scene plus any composited Bedrock entities.
#[allow(clippy::too_many_arguments)]
pub fn render_scene_turntable_with_entities(
    scene: &WorldScene,
    assets: Option<&AssetPack>,
    entities: &[LoadedSceneEntity],
    bounds: Aabb,
    width: u32,
    height: u32,
    frames: usize,
    fps: u32,
    backdrop: Backdrop,
    out_path: &Path,
) -> Result<(), String> {
    let mut sink = VideoSink::open(out_path, width, height, fps)?;
    let frame_count = frames.max(1);
    let mut start = 0usize;
    while start < frame_count {
        let end = (start + FRAME_CHUNK_SIZE).min(frame_count);
        let chunk: Vec<Vec<u8>> = (start..end)
            .into_par_iter()
            .map(|idx| {
                let yaw = 135.0 + 360.0 * (idx as f64) / (frame_count as f64);
                let cam = auto_frame_camera(bounds, yaw, 24.0, 36.0, width, height, 0.14);
                let (_, rgb) =
                    render_scene_frame_with_entities(scene, assets, entities, cam, backdrop);
                rgb
            })
            .collect();
        for frame in &chunk {
            sink.write_frame(frame)?;
        }
        start = end;
    }
    sink.finish()
}

#[derive(Clone, Copy)]
struct ClipVert {
    cx: f32,
    cy: f32,
    cz: f32,
    u: f32,
    v: f32,
}

#[derive(Clone)]
struct TranslucentTri {
    x: [f32; 3],
    y: [f32; 3],
    iz: [f32; 3],
    uz: [f32; 3],
    vz: [f32; 3],
    depth_key: f32,
    light: [f32; 3],
    layer: f32,
    painter: Painter,
    tex: Arc<TexImage>,
    emissive_tex: Option<Arc<TexImage>>,
    /// Adds its light to the picture and hides what is behind, like the laser of the game.
    glowing: bool,
}

/// Per-thread reusable buffers for software mesh rasterization.
pub struct FrameScratch {
    w: usize,
    h: usize,
    ssaa: usize,
    pub(crate) bg: BgMode,
    color: Vec<[u8; 4]>,
    depth: Vec<f32>,
    depth_mode: DepthMode,
    layer: f32,
    pieces: u16,
    painters: Vec<Painter>,
    bg_rows: Vec<[u8; 4]>,
    pub(crate) pose: BedrockPose,
    att_pose: BedrockPose,
    translucent: Vec<TranslucentTri>,
}

impl FrameScratch {
    pub fn new(out_w: u32, out_h: u32, ssaa: u32, bg: BgMode) -> Self {
        let ssaa = if ssaa >= 2 { 2 } else { 1 };
        let w = (out_w as usize).max(1) * ssaa;
        let h = (out_h as usize).max(1) * ssaa;
        let mut bg_rows = Vec::with_capacity(h);
        for py in 0..h {
            let t = if h <= 1 {
                0.0
            } else {
                py as f32 / (h - 1) as f32
            };
            let px = match bg {
                BgMode::Dark => [
                    lerp_u8(36, 20, t),
                    lerp_u8(42, 24, t),
                    lerp_u8(54, 32, t),
                    255,
                ],
                BgMode::Light => [
                    lerp_u8(238, 212, t),
                    lerp_u8(242, 219, t),
                    lerp_u8(246, 227, t),
                    255,
                ],
                BgMode::Transparent => [0, 0, 0, 0],
            };
            bg_rows.push(px);
        }
        Self {
            w,
            h,
            ssaa,
            bg,
            color: vec![[0, 0, 0, 255]; w * h],
            depth: vec![0.0; w * h],
            depth_mode: DepthMode::Exact,
            layer: 1.0,
            pieces: 0,
            painters: Vec::new(),
            bg_rows,
            pose: BedrockPose::default(),
            att_pose: BedrockPose::default(),
            translucent: Vec::new(),
        }
    }

    /// Resolves depth by `mode`; every mode but the exact one also remembers who drew each pixel.
    pub(crate) fn with_depth(mut self, mode: DepthMode) -> Self {
        self.depth_mode = mode;
        if mode != DepthMode::Exact {
            self.painters = vec![Painter::NOBODY; self.w * self.h];
        }
        self
    }

    pub(crate) fn colors(&self) -> &[[u8; 4]] {
        &self.color
    }

    /// Who drew each pixel.
    pub(crate) fn painters(&self) -> &[Painter] {
        &self.painters
    }

    pub(crate) fn clear(&mut self) {
        self.depth.fill(0.0);
        self.painters.fill(Painter::NOBODY);
        self.pieces = 0;
        self.translucent.clear();
        if self.bg == BgMode::Transparent {
            self.color.fill([0, 0, 0, 0]);
            return;
        }
        let w = self.w;
        for (y, row) in self.color.chunks_exact_mut(w).enumerate() {
            row.fill(self.bg_rows[y]);
        }
    }

    /// Runs `draw` and keeps only the pixels whose stencil mark passes `keep`.
    fn through(&mut self, stencil: &[u8], keep: impl Fn(u8) -> bool, draw: impl FnOnce(&mut Self)) {
        MeshRenderer::flush_translucent(self);
        let before = (
            self.color.clone(),
            self.depth.clone(),
            self.painters.clone(),
        );
        draw(self);
        MeshRenderer::flush_translucent(self);
        for (at, _) in stencil.iter().enumerate().filter(|(_, mark)| !keep(**mark)) {
            self.color[at] = before.0[at];
            self.depth[at] = before.1[at];
            if let Some(painter) = self.painters.get_mut(at) {
                *painter = before.2[at];
            }
        }
    }

    /// Runs `draw` over everything drawn so far and leaves the depth as it was.
    fn without_depth(&mut self, draw: impl FnOnce(&mut Self)) {
        let far = vec![0.0; self.depth.len()];
        let before = std::mem::replace(&mut self.depth, far);
        draw(self);
        self.depth = before;
    }

    /// Which pixels `draw` would win, with nothing left of it in the picture.
    fn covered(&mut self, draw: impl FnOnce(&mut Self)) -> Vec<bool> {
        MeshRenderer::flush_translucent(self);
        let before = (
            self.color.clone(),
            self.depth.clone(),
            self.painters.clone(),
        );
        draw(self);
        let won = self.depth.iter().zip(&before.1).map(|(a, b)| a != b);
        let covered = won.collect();
        (self.color, self.depth, self.painters) = before;
        covered
    }

    /// Opens the lens marked `own` inside the circle the game draws around its centre.
    fn open_lens(
        &self,
        stencil: &mut [u8],
        own: u8,
        (right, up): (f64, f64),
        aim: f64,
        cam: &StudioCam,
    ) {
        const DISTANCE: f64 = 90.0;
        const RADIUS: f64 = 80.0;
        const PIXELS_PER_BLOCK: f64 = 16.0;
        let (half_w, half_h) = (self.w as f64 * 0.5, self.h as f64 * 0.5);
        let (scale_x, scale_y) = (half_w / cam.half_w, half_h / cam.half_h);
        let reach = RADIUS / DISTANCE * aim;
        for (at, mark) in stencil.iter_mut().enumerate().filter(|(_, m)| **m == own) {
            let x = ((at % self.w) as f64 + 0.5 - half_w) / scale_x - right * PIXELS_PER_BLOCK;
            let y = (half_h - (at / self.w) as f64 - 0.5) / scale_y - up * PIXELS_PER_BLOCK;
            if x.hypot(y) < reach {
                *mark = !own;
            }
        }
    }

    pub(crate) fn downsample_rgb(&self, out: &mut Vec<u8>) {
        let ow = self.w / self.ssaa;
        let oh = self.h / self.ssaa;
        out.clear();
        out.resize(ow * oh * 3, 0);
        if self.ssaa == 1 {
            for (i, px) in self.color.iter().enumerate() {
                let o = i * 3;
                out[o] = px[0];
                out[o + 1] = px[1];
                out[o + 2] = px[2];
            }
            return;
        }
        let rw = self.w;
        for oy in 0..oh {
            let sy = oy * 2;
            let r0 = sy * rw;
            let r1 = (sy + 1) * rw;
            let dst_row = oy * ow * 3;
            for ox in 0..ow {
                let sx = ox * 2;
                let p0 = self.color[r0 + sx];
                let p1 = self.color[r0 + sx + 1];
                let p2 = self.color[r1 + sx];
                let p3 = self.color[r1 + sx + 1];
                let o = dst_row + ox * 3;
                out[o] = ((u16::from(p0[0])
                    + u16::from(p1[0])
                    + u16::from(p2[0])
                    + u16::from(p3[0])
                    + 2)
                    >> 2) as u8;
                out[o + 1] = ((u16::from(p0[1])
                    + u16::from(p1[1])
                    + u16::from(p2[1])
                    + u16::from(p3[1])
                    + 2)
                    >> 2) as u8;
                out[o + 2] = ((u16::from(p0[2])
                    + u16::from(p1[2])
                    + u16::from(p2[2])
                    + u16::from(p3[2])
                    + 2)
                    >> 2) as u8;
            }
        }
    }

    pub(crate) fn downsample_rgba(&self, out: &mut Vec<u8>) {
        let ow = self.w / self.ssaa;
        let oh = self.h / self.ssaa;
        out.clear();
        out.resize(ow * oh * 4, 0);
        if self.ssaa == 1 {
            for (i, px) in self.color.iter().enumerate() {
                let o = i * 4;
                out[o..o + 4].copy_from_slice(px);
            }
            return;
        }
        let rw = self.w;
        for oy in 0..oh {
            let sy = oy * 2;
            let r0 = sy * rw;
            let r1 = (sy + 1) * rw;
            let dst_row = oy * ow * 4;
            for ox in 0..ow {
                let sx = ox * 2;
                let samples = [
                    self.color[r0 + sx],
                    self.color[r0 + sx + 1],
                    self.color[r1 + sx],
                    self.color[r1 + sx + 1],
                ];
                let a_sum: u32 = samples.iter().map(|s| u32::from(s[3])).sum();
                let o = dst_row + ox * 4;
                let Some(half_a) = a_sum.checked_sub(1).map(|_| a_sum / 2) else {
                    out[o..o + 4].fill(0);
                    continue;
                };
                for c in 0..3 {
                    let weighted: u32 = samples
                        .iter()
                        .map(|s| u32::from(s[c]) * u32::from(s[3]))
                        .sum();
                    out[o + c] = (weighted + half_a).checked_div(a_sum).unwrap_or(0) as u8;
                }
                out[o + 3] = ((a_sum + 2) >> 2) as u8;
            }
        }
    }
}

pub(crate) struct StudioLights {
    key_dir: [f32; 3],
    fill_dir: [f32; 3],
    rim_dir: [f32; 3],
    view_dir: [f32; 3],
    vanilla_hand: bool,
    /// The back of a face is lit as its front.
    one_light: bool,
}

impl StudioLights {
    pub(crate) fn for_camera(cam: &StudioCam) -> Self {
        let combine = |kr: f64, ku: f64, kf: f64| -> [f32; 3] {
            let v = Vec3::new(
                cam.right.x * kr + cam.up.x * ku + cam.forward.x * kf,
                cam.right.y * kr + cam.up.y * ku + cam.forward.y * kf,
                cam.right.z * kr + cam.up.z * ku + cam.forward.z * kf,
            )
            .normalized();
            [v.x as f32, v.y as f32, v.z as f32]
        };
        Self {
            key_dir: combine(0.45, 0.72, -0.53),
            fill_dir: combine(-0.70, -0.18, -0.68),
            rim_dir: combine(-0.22, 0.62, 0.75),
            view_dir: [
                -cam.forward.x as f32,
                -cam.forward.y as f32,
                -cam.forward.z as f32,
            ],
            vanilla_hand: false,
            one_light: false,
        }
    }

    fn vanilla_hand(cam: &StudioCam) -> Self {
        let combine = |kr: f64, ku: f64, kf: f64| -> [f32; 3] {
            let v = Vec3::new(
                cam.right.x * kr + cam.up.x * ku + cam.forward.x * kf,
                cam.right.y * kr + cam.up.y * ku + cam.forward.y * kf,
                cam.right.z * kr + cam.up.z * ku + cam.forward.z * kf,
            )
            .normalized();
            [v.x as f32, v.y as f32, v.z as f32]
        };
        Self {
            key_dir: combine(0.2, 1.0, 0.7),
            fill_dir: combine(-0.2, 1.0, -0.7),
            rim_dir: [0.0, 1.0, 0.0],
            view_dir: [
                -cam.forward.x as f32,
                -cam.forward.y as f32,
                -cam.forward.z as f32,
            ],
            vanilla_hand: true,
            one_light: false,
        }
    }

    /// The two lights of the game's Overworld, which stand still over the world.
    pub(crate) fn overworld(cam: &StudioCam) -> Self {
        let above = |x, z| {
            let v = Vec3::new(x, 1.0, z).normalized();
            [v.x as f32, v.y as f32, v.z as f32]
        };
        Self {
            key_dir: above(0.2, -0.7),
            fill_dir: above(-0.2, 0.7),
            one_light: true,
            ..Self::vanilla_hand(cam)
        }
    }

    #[inline]
    fn shade_normal(&self, n: [f32; 3]) -> [f32; 3] {
        if self.vanilla_hand {
            let l0 =
                (n[0] * self.key_dir[0] + n[1] * self.key_dir[1] + n[2] * self.key_dir[2]).max(0.0);
            let l1 = (n[0] * self.fill_dir[0] + n[1] * self.fill_dir[1] + n[2] * self.fill_dir[2])
                .max(0.0);
            let acc = ((l0 + l1) * 0.6 + 0.4).min(1.0);
            return [acc, acc, acc];
        }
        let hemi = 0.25 + 0.11 * (n[1] * 0.5 + 0.5);
        let ndl_key =
            (n[0] * self.key_dir[0] + n[1] * self.key_dir[1] + n[2] * self.key_dir[2]).max(0.0);
        let ndl_fill =
            (n[0] * self.fill_dir[0] + n[1] * self.fill_dir[1] + n[2] * self.fill_dir[2]).max(0.0);
        let ndl_rim =
            (n[0] * self.rim_dir[0] + n[1] * self.rim_dir[1] + n[2] * self.rim_dir[2]).max(0.0);
        let ndv =
            (n[0] * self.view_dir[0] + n[1] * self.view_dir[1] + n[2] * self.view_dir[2]).abs();
        let fresnel = (1.0 - ndv).powi(3);
        let rim = fresnel * ndl_rim * 0.24;

        let r = (hemi + ndl_key * 0.64 * 1.02 + ndl_fill * 0.24 * 0.88 + rim).min(1.12);
        let g = (hemi + ndl_key * 0.64 * 1.00 + ndl_fill * 0.24 * 0.94 + rim).min(1.12);
        let b = (hemi + ndl_key * 0.64 * 0.96 + ndl_fill * 0.24 * 1.04 + rim).min(1.12);
        [r, g, b]
    }
}

/// Fast CPU studio rasterizer for Bedrock/TaCZ weapon meshes and animations.
pub struct MeshRenderer;

impl MeshRenderer {
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame_rgb(
        assembly: &WeaponAssembly,
        clip: Option<&BedrockClip>,
        time_s: f64,
        bounds: Aabb,
        yaw_deg: f64,
        pitch_deg: f64,
        fov_deg: f64,
        out_w: u32,
        out_h: u32,
        scratch: &mut FrameScratch,
        out_rgb: &mut Vec<u8>,
    ) {
        let cam = StudioCam::from_bounds(bounds, yaw_deg, pitch_deg, fov_deg, out_w, out_h, 0.10);
        Self::rasterize_assembly(assembly, clip, time_s, &cam, scratch);
        scratch.downsample_rgb(out_rgb);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_frame_rgba(
        assembly: &WeaponAssembly,
        clip: Option<&BedrockClip>,
        time_s: f64,
        bounds: Aabb,
        yaw_deg: f64,
        pitch_deg: f64,
        fov_deg: f64,
        out_w: u32,
        out_h: u32,
        scratch: &mut FrameScratch,
        out_rgba: &mut Vec<u8>,
    ) {
        let cam = StudioCam::from_bounds(bounds, yaw_deg, pitch_deg, fov_deg, out_w, out_h, 0.10);
        Self::rasterize_assembly(assembly, clip, time_s, &cam, scratch);
        scratch.downsample_rgba(out_rgba);
    }

    /// Renders any `WeaponView` (including `FirstPerson`, `Ads`, `ThirdPerson`, and `Fp3p`) to RGB24.
    #[allow(clippy::too_many_arguments)]
    pub fn render_view_rgb(
        assembly: &WeaponAssembly,
        cfg: &WeaponRenderConfig<'_>,
        player_assets: &PlayerRenderAssets,
        view: WeaponView,
        time_s: f64,
        bounds: Aabb,
        tp_bounds: Aabb,
        yaw_override: Option<f64>,
        out_w: u32,
        out_h: u32,
        scratch: &mut ViewScratch,
        out_rgb: &mut Vec<u8>,
    ) {
        if view == WeaponView::Fp3p {
            let left_w = out_w / 2;
            let right_w = out_w.saturating_sub(left_w);
            let mut fp_cfg = cfg.clone();
            if cfg.camera_bone.is_none() {
                fp_cfg.hands = true;
            }
            Self::rasterize_single_view(
                assembly,
                &fp_cfg,
                player_assets,
                WeaponView::FirstPerson,
                time_s,
                bounds,
                tp_bounds,
                None,
                left_w,
                out_h,
                &mut scratch.primary,
            );
            scratch.primary.downsample_rgb(&mut scratch.left_buf);

            Self::rasterize_single_view(
                assembly,
                cfg,
                player_assets,
                WeaponView::ThirdPerson,
                time_s,
                bounds,
                tp_bounds,
                yaw_override,
                right_w,
                out_h,
                scratch.secondary.as_mut().unwrap_or(&mut scratch.primary),
            );
            let right_scratch = scratch.secondary.as_ref().unwrap_or(&scratch.primary);
            right_scratch.downsample_rgb(&mut scratch.right_buf);
            blit_side_by_side_rgb(
                &scratch.left_buf,
                left_w,
                &scratch.right_buf,
                right_w,
                out_h,
                scratch.primary.bg,
                out_rgb,
            );
            return;
        }

        Self::rasterize_single_view(
            assembly,
            cfg,
            player_assets,
            view,
            time_s,
            bounds,
            tp_bounds,
            yaw_override,
            out_w,
            out_h,
            &mut scratch.primary,
        );
        scratch.primary.downsample_rgb(out_rgb);
    }

    /// Renders any `WeaponView` (including `FirstPerson`, `Ads`, `ThirdPerson`, and `Fp3p`) to RGBA32.
    #[allow(clippy::too_many_arguments)]
    pub fn render_view_rgba(
        assembly: &WeaponAssembly,
        cfg: &WeaponRenderConfig<'_>,
        player_assets: &PlayerRenderAssets,
        view: WeaponView,
        time_s: f64,
        bounds: Aabb,
        tp_bounds: Aabb,
        yaw_override: Option<f64>,
        out_w: u32,
        out_h: u32,
        scratch: &mut ViewScratch,
        out_rgba: &mut Vec<u8>,
    ) {
        if view == WeaponView::Fp3p {
            let left_w = out_w / 2;
            let right_w = out_w.saturating_sub(left_w);
            let mut fp_cfg = cfg.clone();
            if cfg.camera_bone.is_none() {
                fp_cfg.hands = true;
            }
            Self::rasterize_single_view(
                assembly,
                &fp_cfg,
                player_assets,
                WeaponView::FirstPerson,
                time_s,
                bounds,
                tp_bounds,
                None,
                left_w,
                out_h,
                &mut scratch.primary,
            );
            scratch.primary.downsample_rgba(&mut scratch.left_buf);

            Self::rasterize_single_view(
                assembly,
                cfg,
                player_assets,
                WeaponView::ThirdPerson,
                time_s,
                bounds,
                tp_bounds,
                yaw_override,
                right_w,
                out_h,
                scratch.secondary.as_mut().unwrap_or(&mut scratch.primary),
            );
            let right_scratch = scratch.secondary.as_ref().unwrap_or(&scratch.primary);
            right_scratch.downsample_rgba(&mut scratch.right_buf);
            blit_side_by_side_rgba(
                &scratch.left_buf,
                left_w,
                &scratch.right_buf,
                right_w,
                out_h,
                scratch.primary.bg,
                out_rgba,
            );
            return;
        }

        Self::rasterize_single_view(
            assembly,
            cfg,
            player_assets,
            view,
            time_s,
            bounds,
            tp_bounds,
            yaw_override,
            out_w,
            out_h,
            &mut scratch.primary,
        );
        scratch.primary.downsample_rgba(out_rgba);
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_single_view(
        assembly: &WeaponAssembly,
        cfg: &WeaponRenderConfig<'_>,
        player_assets: &PlayerRenderAssets,
        view: WeaponView,
        time_s: f64,
        bounds: Aabb,
        tp_bounds: Aabb,
        yaw_override: Option<f64>,
        out_w: u32,
        out_h: u32,
        scratch: &mut FrameScratch,
    ) {
        if cfg.shows_person(view) && !assembly.is_vehicle_like(cfg) {
            Self::rasterize_third_person(
                assembly,
                cfg,
                player_assets,
                view,
                time_s,
                tp_bounds,
                yaw_override,
                out_w,
                out_h,
                scratch,
            );
            return;
        }

        scratch.clear();
        cfg.evaluate_weapon_pose(&assembly.model, time_s, &mut scratch.pose);

        let (model_root, view_bounds, effective_view) = match view {
            WeaponView::Ground => {
                let root = assembly
                    .model
                    .positioning_transform(&scratch.pose, "ground")
                    .and_then(|m| m.invert())
                    .unwrap_or(Affine3x4::IDENTITY);
                let b = assembly
                    .model
                    .bounds(&scratch.pose, &root)
                    .unwrap_or(bounds);
                (root, b, WeaponView::Ground)
            }
            WeaponView::Fixed => {
                let found = assembly.model.positioning_transform(&scratch.pose, "fixed");
                if let Some(m) = found {
                    let root = m.invert().unwrap_or(Affine3x4::IDENTITY);
                    let b = assembly
                        .model
                        .bounds(&scratch.pose, &root)
                        .unwrap_or(bounds);
                    (root, b, WeaponView::Fixed)
                } else {
                    (Affine3x4::IDENTITY, bounds, WeaponView::Left)
                }
            }
            WeaponView::ThirdPerson => (Affine3x4::IDENTITY, tp_bounds, WeaponView::IsoFl),
            other => (Affine3x4::IDENTITY, bounds, other),
        };

        let mut viewer = match effective_view {
            WeaponView::Ads => Viewer::Shooter(1.0),
            _ => Viewer::Studio,
        };
        let cam = match effective_view {
            WeaponView::FirstPerson => {
                let base_fov = cfg.fov.unwrap_or(70.0);
                let (aim_blend, iron_zoom) = cfg.scenario.as_ref().map_or((0.0, 1.0), |sc| {
                    let f = sc.frame_at(time_s);
                    (f.aim_blend, f.iron_zoom)
                });
                let aimed_fov = assembly.ads_fov().unwrap_or(base_fov / iron_zoom.max(1.0));
                let (raised, fov) = cfg.aim.as_ref().map_or_else(
                    || (aim_blend, base_fov + (aimed_fov - base_fov) * aim_blend),
                    |track| track.at(time_s),
                );
                viewer = Viewer::Shooter(raised);
                let idle_basis = cfg
                    .camera_bone
                    .as_deref()
                    .and_then(|name| assembly.camera_basis_for_target(&scratch.pose, name, cfg))
                    .or_else(|| assembly.model.first_person_camera(&scratch.pose, false))
                    .or_else(|| assembly.ads_camera_basis(&scratch.pose, cfg));
                let basis = if aim_blend > 1e-4 {
                    match (idle_basis, assembly.ads_camera_basis(&scratch.pose, cfg)) {
                        (Some(idle), Some(ads)) => {
                            Some(blend_fp_camera_basis(idle, ads, aim_blend))
                        }
                        (Some(idle), None) => Some(idle),
                        (None, ads) => ads,
                    }
                } else {
                    idle_basis
                };
                if let Some(basis) = basis {
                    StudioCam::from_basis(
                        basis.eye,
                        basis.right,
                        basis.up,
                        basis.forward,
                        fov,
                        out_w,
                        out_h,
                    )
                } else {
                    StudioCam::from_bounds(view_bounds, 180.0, 0.0, fov, out_w, out_h, 0.10)
                }
            }
            WeaponView::Ads => {
                if let Some(basis) = assembly.ads_camera_basis(&scratch.pose, cfg) {
                    let fov = cfg.fov.or_else(|| assembly.ads_fov()).unwrap_or(70.0);
                    StudioCam::from_basis(
                        basis.eye,
                        basis.right,
                        basis.up,
                        basis.forward,
                        fov,
                        out_w,
                        out_h,
                    )
                } else {
                    let (yaw, pitch, default_fov, _) = effective_view.angles_fov_label();
                    StudioCam::from_bounds(
                        view_bounds,
                        yaw_override.unwrap_or(yaw),
                        pitch,
                        cfg.fov.unwrap_or(default_fov),
                        out_w,
                        out_h,
                        0.10,
                    )
                }
            }
            other => {
                let (yaw, pitch, default_fov, _) = other.angles_fov_label();
                StudioCam::from_bounds(
                    view_bounds,
                    yaw_override.unwrap_or(yaw),
                    pitch,
                    cfg.fov.unwrap_or(default_fov),
                    out_w,
                    out_h,
                    0.10,
                )
            }
        };

        let lights = StudioLights::for_camera(&cam);
        let is_exterior = !matches!(effective_view, WeaponView::FirstPerson | WeaponView::Ads);
        if cfg.floor && is_exterior {
            Self::rasterize_studio_floor(view_bounds, 0.0, scratch.bg, &cam, &lights, scratch);
        }

        Self::rasterize_weapon_with_config(
            assembly,
            cfg,
            viewer,
            &model_root,
            &cam,
            &lights,
            scratch,
        );

        for passenger in &cfg.passengers {
            if let Some((seat_mat, true)) =
                assembly.find_mount_transform(&scratch.pose, &passenger.target, cfg)
            {
                let ppose = evaluate_passenger_pose(
                    passenger.stance,
                    cfg.player_clip,
                    cfg.player_lower_clip,
                    time_s,
                );
                let proot = model_root.mul(&seat_mat);
                Self::rasterize_character_3p(player_assets, &ppose, &proot, &cam, &lights, scratch);
            }
        }

        if cfg.scale_ref && is_exterior {
            let model_only_bounds = assembly.bounds_at_config(cfg, time_s);
            let ref_root = scale_ref_root(model_only_bounds);
            Self::rasterize_character_3p(
                player_assets,
                &PlayerPose::default(),
                &ref_root,
                &cam,
                &lights,
                scratch,
            );
        }

        if cfg.hands {
            let hand_lights = StudioLights::vanilla_hand(&cam);
            if let Some((rmat, true)) = assembly
                .model
                .mount_transform(&scratch.pose, "righthand_pos")
            {
                let rmat = model_root.mul(&rmat);
                Self::rasterize_fp_hand(player_assets, true, &rmat, &cam, &hand_lights, scratch);
            }
            if let Some((lmat, true)) = assembly
                .model
                .mount_transform(&scratch.pose, "lefthand_pos")
            {
                let lmat = model_root.mul(&lmat);
                Self::rasterize_fp_hand(player_assets, false, &lmat, &cam, &hand_lights, scratch);
            }
        }

        Self::flush_translucent(scratch);
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_third_person(
        assembly: &WeaponAssembly,
        cfg: &WeaponRenderConfig<'_>,
        player_assets: &PlayerRenderAssets,
        view: WeaponView,
        time_s: f64,
        tp_bounds: Aabb,
        yaw_override: Option<f64>,
        out_w: u32,
        out_h: u32,
        scratch: &mut FrameScratch,
    ) {
        scratch.clear();
        let (default_yaw, pitch, default_fov, _) = view.angles_fov_label();
        let cam = StudioCam::from_bounds(
            tp_bounds,
            yaw_override.unwrap_or(default_yaw),
            pitch,
            cfg.fov.unwrap_or(default_fov),
            out_w,
            out_h,
            0.08,
        );
        let lights = StudioLights::for_camera(&cam);

        if cfg.floor {
            Self::rasterize_studio_floor(tp_bounds, 0.0, scratch.bg, &cam, &lights, scratch);
        }

        let player_pose = cfg.evaluate_player_pose_3p(time_s);
        Self::rasterize_character_3p(
            player_assets,
            &player_pose,
            &Affine3x4::IDENTITY,
            &cam,
            &lights,
            scratch,
        );

        cfg.evaluate_weapon_pose_3p(&assembly.model, time_s, &mut scratch.pose);
        let weapon_root =
            thirdperson_weapon_root(&assembly.model, &scratch.pose, &player_pose, cfg.tp_scale);
        Self::rasterize_weapon_with_config(
            assembly,
            cfg,
            Viewer::Bystander,
            &weapon_root,
            &cam,
            &lights,
            scratch,
        );

        Self::flush_translucent(scratch);
    }

    pub(crate) fn rasterize_character_3p(
        player_assets: &PlayerRenderAssets,
        pose: &PlayerPose,
        root: &Affine3x4,
        cam: &StudioCam,
        lights: &StudioLights,
        scratch: &mut FrameScratch,
    ) {
        for (quads, mat) in player_assets.visible_skin(pose) {
            let world = root.mul(&mat);
            Self::rasterize_bone_quads(quads, &world, &player_assets.skin, cam, lights, scratch);
        }
        scratch.layer = WORN_LAYER;
        if let Some(ref tex2) = player_assets.armor_layer2 {
            for (quads, mat) in player_assets.armor_rig.posed_layer2(pose) {
                let world = root.mul(&mat);
                Self::rasterize_bone_quads(quads, &world, tex2, cam, lights, scratch);
            }
        }
        if let Some(ref tex1) = player_assets.armor_layer1 {
            for (quads, mat) in player_assets.armor_rig.posed_layer1(pose) {
                let world = root.mul(&mat);
                Self::rasterize_bone_quads(quads, &world, tex1, cam, lights, scratch);
            }
        }
        for wearable in &player_assets.wearables {
            for (quads, mat) in wearable.posed_quads(pose) {
                let world = root.mul(&mat);
                Self::rasterize_bone_quads(&quads, &world, &wearable.texture, cam, lights, scratch);
            }
        }
        scratch.layer = 1.0;
    }

    fn rasterize_fp_hand(
        player_assets: &PlayerRenderAssets,
        is_right: bool,
        hand_mat: &Affine3x4,
        cam: &StudioCam,
        lights: &StudioLights,
        scratch: &mut FrameScratch,
    ) {
        let skin_quads = if is_right {
            &player_assets.rig.fp_right_arm
        } else {
            &player_assets.rig.fp_left_arm
        };
        Self::rasterize_bone_quads(
            skin_quads,
            hand_mat,
            &player_assets.skin,
            cam,
            lights,
            scratch,
        );

        let suppress_armor = if is_right {
            player_assets.suppress_fp_right_armor
        } else {
            player_assets.suppress_fp_left_armor
        };
        if !suppress_armor && let Some(ref tex1) = player_assets.armor_layer1 {
            let armor_quads = if is_right {
                &player_assets.armor_rig.layer1_fp_right_arm
            } else {
                &player_assets.armor_rig.layer1_fp_left_arm
            };
            Self::rasterize_bone_quads(armor_quads, hand_mat, tex1, cam, lights, scratch);
        }

        if !player_assets.wearables.is_empty() {
            let want_slot = if is_right {
                HumanoidSlot::RightArm
            } else {
                HumanoidSlot::LeftArm
            };
            let fp_xform = hand_mat.mul(&fp_from_humanoid_world());
            for wearable in &player_assets.wearables {
                for (i, bone) in wearable.model.bones.iter().enumerate() {
                    if wearable.bone_slots[i] != Some(want_slot)
                        || bone.quads.is_empty()
                        || !wearable.bind_pose.visible[i]
                    {
                        continue;
                    }
                    let world = fp_xform.mul(&wearable.bind_pose.world_mats[i]);
                    Self::rasterize_bone_quads(
                        &bone.quads,
                        &world,
                        &wearable.texture,
                        cam,
                        lights,
                        scratch,
                    );
                }
            }
        }
    }

    pub(crate) fn rasterize_studio_floor(
        bounds: Aabb,
        floor_y: f64,
        bg: BgMode,
        cam: &StudioCam,
        lights: &StudioLights,
        scratch: &mut FrameScratch,
    ) {
        let x0 = (bounds.min_x.floor() as i32 - 1).min(-2);
        let x1 = (bounds.max_x.ceil() as i32 + 1).max(2);
        let z0 = (bounds.min_z.floor() as i32 - 1).min(-2);
        let z1 = (bounds.max_z.ceil() as i32 + 1).max(2);
        let tex = if bg == BgMode::Light {
            studio_grid_tex()
        } else {
            dark_studio_grid_tex()
        };
        let y = floor_y as f32;
        let mut quads = Vec::with_capacity(((x1 - x0).max(1) * (z1 - z0).max(1)) as usize);
        for gz in z0..z1 {
            for gx in x0..x1 {
                let fx0 = gx as f32;
                let fx1 = (gx + 1) as f32;
                let fz0 = gz as f32;
                let fz1 = (gz + 1) as f32;
                quads.push(BedrockQuad {
                    verts: [[fx1, y, fz1], [fx1, y, fz0], [fx0, y, fz0], [fx0, y, fz1]],
                    uvs: [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
                    normal: [0.0, 1.0, 0.0],
                    double_sided: true,
                    cube: 0,
                });
            }
        }
        Self::rasterize_bone_quads(&quads, &Affine3x4::IDENTITY, &tex, cam, lights, scratch);
    }

    fn rasterize_assembly(
        assembly: &WeaponAssembly,
        clip: Option<&BedrockClip>,
        time_s: f64,
        cam: &StudioCam,
        scratch: &mut FrameScratch,
    ) {
        scratch.clear();
        let lights = StudioLights::for_camera(cam);
        assembly
            .model
            .evaluate_pose(clip, time_s, &mut scratch.pose);
        Self::rasterize_weapon_with_root(assembly, &Affine3x4::IDENTITY, cam, &lights, scratch);
        Self::flush_translucent(scratch);
    }

    fn rasterize_weapon_with_root(
        assembly: &WeaponAssembly,
        root: &Affine3x4,
        cam: &StudioCam,
        lights: &StudioLights,
        scratch: &mut FrameScratch,
    ) {
        let default_cfg = WeaponRenderConfig::default();
        Self::rasterize_weapon_with_config(
            assembly,
            &default_cfg,
            Viewer::Studio,
            root,
            cam,
            lights,
            scratch,
        );
    }

    /// Draws the gun with everything it wears.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rasterize_weapon_with_config(
        assembly: &WeaponAssembly,
        cfg: &WeaponRenderConfig<'_>,
        viewer: Viewer,
        root: &Affine3x4,
        cam: &StudioCam,
        lights: &StudioLights,
        scratch: &mut FrameScratch,
    ) {
        let studio = Studio { cfg, cam, lights };
        let looked_through = match viewer {
            Viewer::Shooter(aim) => assembly
                .attachments
                .iter()
                .find(|att| att.lens().is_some())
                .map(|att| (att, aim)),
            Viewer::Bystander | Viewer::Studio => None,
        };
        let rest = |scratch: &mut FrameScratch| {
            Self::rasterize_gun(assembly, &studio, root, scratch);
            let others = assembly
                .attachments
                .iter()
                .filter(|att| looked_through.is_none_or(|(optic, _)| !std::ptr::eq(*att, optic)));
            for att in others {
                Self::rasterize_attachment(
                    att,
                    assembly,
                    &studio,
                    root,
                    |part| !matches!(part, Part::Division(_)),
                    scratch,
                );
            }
        };
        if let Some((optic, aim)) = looked_through {
            let stencil = Self::rasterize_optic(optic, assembly, &studio, aim, root, scratch);
            let clear_of_lens: fn(u8) -> bool = match optic.lens() {
                Some(display) if !display.scope => |_| true,
                Some(display) if display.sight => |mark| mark < 127,
                _ => |mark| mark == 0,
            };
            scratch.through(&stencil, clear_of_lens, rest);
        } else {
            rest(scratch);
        }
        for att in &assembly.attachments {
            Self::rasterize_laser(att, assembly, &studio, viewer, root, scratch);
        }
    }

    /// The beam of `BeamRenderer`: a square rod of light that fades out towards its far end.
    fn rasterize_laser(
        att: &WeaponAttachment,
        assembly: &WeaponAssembly,
        studio: &Studio<'_>,
        viewer: Viewer,
        root: &Affine3x4,
        scratch: &mut FrameScratch,
    ) {
        let Some(laser) = att.display().map(|display| display.laser) else {
            return;
        };
        let (length, width) = match viewer {
            Viewer::Shooter(_) => laser.own,
            Viewer::Bystander => laser.others,
            Viewer::Studio => return,
        };
        let Some(local_root) = att.placed(
            &assembly.model,
            &scratch.pose,
            &studio.cfg.overrides,
            &mut scratch.att_pose,
        ) else {
            return;
        };
        let Some((bone, true)) = att.model.mount_transform(&scratch.att_pose, Laser::BONE) else {
            return;
        };
        let half = 0.5 * width;
        let corners = [(-half, -half), (-half, half), (half, half), (half, -half)];
        let sides: Vec<BedrockQuad> = (0..corners.len())
            .map(|side| {
                let ((ax, ay), (bx, by)) = (corners[side], corners[(side + 1) % corners.len()]);
                BedrockQuad {
                    verts: [
                        [ax, ay, 0.0],
                        [bx, by, 0.0],
                        [bx, by, -length],
                        [ax, ay, -length],
                    ],
                    uvs: [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
                    normal: [0.0, 1.0, 0.0],
                    double_sided: true,
                    cube: 0,
                }
            })
            .collect();
        Self::flush_translucent(scratch);
        Self::rasterize_bone_quads_ex(
            &sides,
            &root.mul(&local_root).mul(&bone),
            &optics::fading(),
            studio.cam,
            studio.lights,
            true,
            None,
            laser.color,
            scratch,
        );
        for tri in &mut scratch.translucent {
            tri.glowing = true;
        }
        Self::draw_translucent(scratch);
    }

    /// Draws a sight or a scope the way `BedrockAttachmentModel` does and returns its stencil:
    /// `n` where the lens `n` shows, the inverse of `n` where a scope is open.
    fn rasterize_optic(
        att: &WeaponAttachment,
        assembly: &WeaponAssembly,
        studio: &Studio<'_>,
        aim: f64,
        root: &Affine3x4,
        scratch: &mut FrameScratch,
    ) -> Vec<u8> {
        let mut stencil = vec![0u8; scratch.w * scratch.h];
        let Some(display) = att.lens() else {
            return stencil;
        };
        let lenses = &att.optics.oculars;
        let both = display.scope && display.sight;
        let draw = |part: Part, scratch: &mut FrameScratch| {
            Self::rasterize_attachment(att, assembly, studio, root, |p| p == part, scratch);
        };
        let mark = |scope: bool, stencil: &mut [u8], scratch: &mut FrameScratch| {
            for (index, _) in lenses
                .iter()
                .enumerate()
                .rev()
                .filter(|(_, o)| o.scope == scope)
            {
                let own = index as u8 + 1;
                let covered = scratch.covered(|scratch| {
                    Self::rasterize_stamp(att, index, assembly, studio, root, scratch);
                });
                for (mark, _) in stencil.iter_mut().zip(covered).filter(|(_, c)| *c) {
                    *mark = own.max(*mark);
                }
            }
        };
        if !display.scope {
            mark(false, &mut stencil, scratch);
            for index in 0..att.optics.divisions {
                scratch.without_depth(|scratch| {
                    scratch.through(
                        &stencil,
                        |mark| usize::from(mark) == index + 1,
                        |scratch| draw(Part::Division(index), scratch),
                    );
                });
            }
            draw(Part::Body, scratch);
            Self::rasterize_attachment(att, assembly, studio, root, |p| p == Part::Plain, scratch);
            Self::flush_translucent(scratch);
            return stencil;
        }
        draw(Part::Ring, scratch);
        Self::flush_translucent(scratch);
        mark(both, &mut stencil, scratch);
        scratch.through(
            &stencil,
            |mark| mark == 0,
            |scratch| draw(Part::Body, scratch),
        );
        if both {
            mark(false, &mut stencil, scratch);
        }
        let magnifies = |index: usize| !both || lenses[index].scope;
        if optics::opens(&att.texture) {
            for index in (0..lenses.len()).filter(|&index| magnifies(index)) {
                if let Some(center) = att.lens_center(index, assembly, studio, root, scratch) {
                    scratch.open_lens(&mut stencil, index as u8 + 1, center, aim, studio.cam);
                }
            }
        }
        for index in 0..lenses.len().min(att.optics.divisions) {
            let own = index as u8 + 1;
            let shown = if magnifies(index) {
                scratch.through(
                    &stencil,
                    |mark| mark == own,
                    |scratch| draw(Part::Ocular(index), scratch),
                );
                !own
            } else {
                own
            };
            scratch.through(
                &stencil,
                |mark| mark == shown,
                |scratch| draw(Part::Division(index), scratch),
            );
        }
        Self::rasterize_attachment(att, assembly, studio, root, |p| p == Part::Plain, scratch);
        Self::flush_translucent(scratch);
        stencil
    }

    /// The bare shape of an eyepiece, solid wherever the shader of the game keeps a fragment.
    fn rasterize_stamp(
        att: &WeaponAttachment,
        lens: usize,
        assembly: &WeaponAssembly,
        studio: &Studio<'_>,
        root: &Affine3x4,
        scratch: &mut FrameScratch,
    ) {
        Self::rasterize_parts(
            att,
            &att.stamp,
            assembly,
            studio,
            root,
            |part| part == Part::Ocular(lens),
            scratch,
        );
    }

    fn rasterize_attachment(
        att: &WeaponAttachment,
        assembly: &WeaponAssembly,
        studio: &Studio<'_>,
        root: &Affine3x4,
        shown: impl Fn(Part) -> bool,
        scratch: &mut FrameScratch,
    ) {
        Self::rasterize_parts(att, &att.texture, assembly, studio, root, shown, scratch);
    }

    fn rasterize_parts(
        att: &WeaponAttachment,
        texture: &Arc<TexImage>,
        assembly: &WeaponAssembly,
        studio: &Studio<'_>,
        root: &Affine3x4,
        shown: impl Fn(Part) -> bool,
        scratch: &mut FrameScratch,
    ) {
        let Studio { cfg, cam, lights } = *studio;
        let Some(local_root) = att.placed(
            &assembly.model,
            &scratch.pose,
            &cfg.overrides,
            &mut scratch.att_pose,
        ) else {
            return;
        };
        let emissive_mask = if cfg.emissive_bones.is_empty() {
            Vec::new()
        } else {
            att.model.emissive_bone_mask(&cfg.emissive_bones)
        };
        let att_root = root.mul(&local_root);
        for (bone_idx, bone) in att.model.bones.iter().enumerate() {
            let part = att.optics.parts[bone_idx];
            let asked_for = matches!(part, Part::Division(_)) && shown(part);
            let visible = asked_for || (scratch.att_pose.visible[bone_idx] && shown(part));
            if !visible || bone.quads.is_empty() {
                continue;
            }
            let mat = att_root.mul(&scratch.att_pose.world_mats[bone_idx]);
            let emissive = emissive_mask.get(bone_idx).copied().unwrap_or(false);
            Self::rasterize_bone_quads_ex(
                &bone.quads,
                &mat,
                texture,
                cam,
                lights,
                emissive,
                None,
                [1.0, 1.0, 1.0],
                scratch,
            );
        }
    }

    fn rasterize_gun(
        assembly: &WeaponAssembly,
        studio: &Studio<'_>,
        root: &Affine3x4,
        scratch: &mut FrameScratch,
    ) {
        let Studio { cfg, cam, lights } = *studio;
        let emissive_mask = if cfg.emissive_bones.is_empty() {
            Vec::new()
        } else {
            assembly.model.emissive_bone_mask(&cfg.emissive_bones)
        };
        let em_tex = cfg.emissive_texture.as_ref();
        for (bone_idx, bone) in assembly.model.bones.iter().enumerate() {
            if !scratch.pose.visible[bone_idx]
                || scratch
                    .pose
                    .skip_self_quads
                    .get(bone_idx)
                    .copied()
                    .unwrap_or(false)
                || bone.quads.is_empty()
            {
                continue;
            }
            let mat = root.mul(&scratch.pose.world_mats[bone_idx]);
            let emissive = emissive_mask.get(bone_idx).copied().unwrap_or(false);
            Self::rasterize_bone_quads_ex(
                &bone.quads,
                &mat,
                &assembly.texture,
                cam,
                lights,
                emissive,
                em_tex,
                [1.0, 1.0, 1.0],
                scratch,
            );
        }

        if scratch.pose.additional_magazine_active
            && let Some(&add_idx) = assembly.model.bone_index.get("additional_magazine")
            && scratch.pose.visible.get(add_idx).copied().unwrap_or(false)
        {
            let second = root.mul(&scratch.pose.world_mats[add_idx]);
            for (bone_idx, bone) in assembly.model.bones.iter().enumerate() {
                let Some(within) = scratch.pose.in_magazine.get(bone_idx).copied().flatten() else {
                    continue;
                };
                if scratch
                    .pose
                    .skip_self_quads
                    .get(bone_idx)
                    .copied()
                    .unwrap_or(false)
                    || bone.quads.is_empty()
                {
                    continue;
                }
                let mat = second.mul(&within);
                let emissive = emissive_mask.get(bone_idx).copied().unwrap_or(false);
                Self::rasterize_bone_quads_ex(
                    &bone.quads,
                    &mat,
                    &assembly.texture,
                    cam,
                    lights,
                    emissive,
                    em_tex,
                    [1.0, 1.0, 1.0],
                    scratch,
                );
            }
        }
    }

    pub(crate) fn flush_translucent(scratch: &mut FrameScratch) {
        scratch
            .translucent
            .sort_by(|a, b| b.depth_key.total_cmp(&a.depth_key));
        Self::draw_translucent(scratch);
    }

    fn draw_translucent(scratch: &mut FrameScratch) {
        if !scratch.translucent.is_empty() {
            let mut tris = std::mem::take(&mut scratch.translucent);
            for tri in &tris {
                match scratch.depth_mode {
                    DepthMode::Exact => rasterize_translucent_tri(tri, &ExactPlane, scratch),
                    DepthMode::Unrounded => {
                        let plane =
                            UnroundedPlane::new(tri.x, tri.y, tri.iz, tri.layer, tri.painter);
                        rasterize_translucent_tri(tri, &plane, scratch);
                    }
                    DepthMode::Game(game) => {
                        let plane = game.plane(tri.x, tri.y, tri.iz, tri.layer, tri.painter);
                        rasterize_translucent_tri(tri, &plane, scratch);
                    }
                }
            }
            tris.clear();
            scratch.translucent = tris;
        }
    }

    fn rasterize_bone_quads(
        quads: &[BedrockQuad],
        world_mat: &Affine3x4,
        tex: &Arc<TexImage>,
        cam: &StudioCam,
        lights: &StudioLights,
        scratch: &mut FrameScratch,
    ) {
        Self::rasterize_bone_quads_ex(
            quads,
            world_mat,
            tex,
            cam,
            lights,
            false,
            None,
            [1.0, 1.0, 1.0],
            scratch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_bone_quads_ex(
        quads: &[BedrockQuad],
        world_mat: &Affine3x4,
        tex: &Arc<TexImage>,
        cam: &StudioCam,
        lights: &StudioLights,
        emissive: bool,
        emissive_tex: Option<&Arc<TexImage>>,
        tint: [f32; 3],
        scratch: &mut FrameScratch,
    ) {
        let m = &world_mat.0;
        let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
            + m[2] * (m[4] * m[9] - m[5] * m[8]);
        let flipped_winding = det < 0.0;
        let normal_mat = world_mat
            .invert()
            .map(|inv| Affine3x4::normal_matrix_from_inverse(&inv))
            .unwrap_or_else(|| world_mat.linear_mat3());

        let rw = scratch.w as f32;
        let rh = scratch.h as f32;
        let scale_x = (rw * 0.5) / cam.half_w as f32;
        let scale_y = (rh * 0.5) / cam.half_h as f32;
        let half_rw = rw * 0.5;
        let half_rh = rh * 0.5;

        let rx = cam.right.x as f32;
        let ry = cam.right.y as f32;
        let rz = cam.right.z as f32;
        let ux = cam.up.x as f32;
        let uy = cam.up.y as f32;
        let uz = cam.up.z as f32;
        let fx = cam.forward.x as f32;
        let fy = cam.forward.y as f32;
        let fz = cam.forward.z as f32;
        let ex = cam.eye.x as f32;
        let ey = cam.eye.y as f32;
        let ez = cam.eye.z as f32;

        let mf = [
            m[0] as f32,
            m[1] as f32,
            m[2] as f32,
            m[3] as f32,
            m[4] as f32,
            m[5] as f32,
            m[6] as f32,
            m[7] as f32,
            m[8] as f32,
            m[9] as f32,
            m[10] as f32,
            m[11] as f32,
        ];

        let has_translucent = tex.has_translucent;
        let em_tex_ref = emissive_tex.map(Arc::as_ref);
        let near = scratch.depth_mode.near();
        let layer = scratch.layer;
        let piece = scratch.pieces;
        scratch.pieces = piece.wrapping_add(1);
        for q in quads {
            let (wnx, wny, wnz) = normal_mat.apply_normal(
                f64::from(q.normal[0]),
                f64::from(q.normal[1]),
                f64::from(q.normal[2]),
            );
            let mut n = [wnx as f32, wny as f32, wnz as f32];
            if flipped_winding {
                n = [-n[0], -n[1], -n[2]];
            }

            let mut cv = [ClipVert {
                cx: 0.0,
                cy: 0.0,
                cz: 0.0,
                u: 0.0,
                v: 0.0,
            }; 4];
            for (i, slot) in cv.iter_mut().enumerate() {
                let p = q.verts[i];
                let wx = mf[0] * p[0] + mf[1] * p[1] + mf[2] * p[2] + mf[3];
                let wy = mf[4] * p[0] + mf[5] * p[1] + mf[6] * p[2] + mf[7];
                let wz = mf[8] * p[0] + mf[9] * p[1] + mf[10] * p[2] + mf[11];
                let dx = wx - ex;
                let dy = wy - ey;
                let dz = wz - ez;
                *slot = ClipVert {
                    cx: dx * rx + dy * ry + dz * rz,
                    cy: dx * ux + dy * uy + dz * uz,
                    cz: dx * fx + dy * fy + dz * fz,
                    u: q.uvs[i][0],
                    v: q.uvs[i][1],
                };
            }

            let tri_indices = if flipped_winding {
                [[0, 2, 1], [0, 3, 2]]
            } else {
                [[0, 1, 2], [0, 2, 3]]
            };

            let face_light = if emissive {
                tint
            } else {
                let l = lights.shade_normal(n);
                [l[0] * tint[0], l[1] * tint[1], l[2] * tint[2]]
            };
            let mut back_light: Option<[f32; 3]> = None;
            let painter = Painter {
                piece,
                cube: q.cube,
            };

            for [i0, i1, i2] in tri_indices {
                let mut clipped = [cv[0]; 4];
                let nverts = if cam.ortho {
                    clipped[0] = cv[i0];
                    clipped[1] = cv[i1];
                    clipped[2] = cv[i2];
                    3
                } else {
                    clip_tri_near(cv[i0], cv[i1], cv[i2], near, &mut clipped)
                };
                if nverts < 3 {
                    continue;
                }
                let fan_count = nverts - 2;
                for f in 0..fan_count {
                    let v0 = clipped[0];
                    let v1 = clipped[f + 1];
                    let v2 = clipped[f + 2];
                    let (iz0, iz1, iz2, mut x, mut y) = if cam.ortho {
                        let iz0 = 1.0 / (v0.cz + 1000.0).max(1.0);
                        let iz1 = 1.0 / (v1.cz + 1000.0).max(1.0);
                        let iz2 = 1.0 / (v2.cz + 1000.0).max(1.0);
                        (
                            iz0,
                            iz1,
                            iz2,
                            [
                                half_rw + v0.cx * scale_x,
                                half_rw + v1.cx * scale_x,
                                half_rw + v2.cx * scale_x,
                            ],
                            [
                                half_rh - v0.cy * scale_y,
                                half_rh - v1.cy * scale_y,
                                half_rh - v2.cy * scale_y,
                            ],
                        )
                    } else {
                        let iz0 = 1.0 / v0.cz;
                        let iz1 = 1.0 / v1.cz;
                        let iz2 = 1.0 / v2.cz;
                        (
                            iz0,
                            iz1,
                            iz2,
                            [
                                half_rw + v0.cx * iz0 * scale_x,
                                half_rw + v1.cx * iz1 * scale_x,
                                half_rw + v2.cx * iz2 * scale_x,
                            ],
                            [
                                half_rh - v0.cy * iz0 * scale_y,
                                half_rh - v1.cy * iz1 * scale_y,
                                half_rh - v2.cy * iz2 * scale_y,
                            ],
                        )
                    };
                    let mut iz = [iz0, iz1, iz2];
                    let mut uz = [v0.u * iz0, v1.u * iz1, v2.u * iz2];
                    let mut vz = [v0.v * iz0, v1.v * iz1, v2.v * iz2];

                    let signed_area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
                    if signed_area.abs() < 1e-4 {
                        continue;
                    }
                    let mut light = face_light;
                    let pos_area = if signed_area > 0.0 {
                        if !q.double_sided {
                            continue;
                        }
                        x.swap(1, 2);
                        y.swap(1, 2);
                        iz.swap(1, 2);
                        uz.swap(1, 2);
                        vz.swap(1, 2);
                        light = if emissive {
                            tint
                        } else if lights.one_light {
                            face_light
                        } else {
                            *back_light.get_or_insert_with(|| {
                                let l = lights.shade_normal([-n[0], -n[1], -n[2]]);
                                [l[0] * tint[0], l[1] * tint[1], l[2] * tint[2]]
                            })
                        };
                        signed_area
                    } else {
                        -signed_area
                    };

                    if has_translucent {
                        scratch.translucent.push(TranslucentTri {
                            x,
                            y,
                            iz,
                            uz,
                            vz,
                            depth_key: (v0.cz + v1.cz + v2.cz) * (1.0 / 3.0),
                            light,
                            layer,
                            painter,
                            tex: Arc::clone(tex),
                            emissive_tex: emissive_tex.cloned(),
                            glowing: false,
                        });
                    } else {
                        match scratch.depth_mode {
                            DepthMode::Exact => rasterize_opaque_tri(
                                x,
                                y,
                                iz,
                                uz,
                                vz,
                                pos_area,
                                light,
                                tex,
                                em_tex_ref,
                                &ExactPlane,
                                scratch,
                            ),
                            DepthMode::Unrounded => rasterize_opaque_tri(
                                x,
                                y,
                                iz,
                                uz,
                                vz,
                                pos_area,
                                light,
                                tex,
                                em_tex_ref,
                                &UnroundedPlane::new(x, y, iz, layer, painter),
                                scratch,
                            ),
                            DepthMode::Game(game) => rasterize_opaque_tri(
                                x,
                                y,
                                iz,
                                uz,
                                vz,
                                pos_area,
                                light,
                                tex,
                                em_tex_ref,
                                &game.plane(x, y, iz, layer, painter),
                                scratch,
                            ),
                        }
                    }
                }
            }
        }
    }
}

fn dark_studio_grid_tex() -> Arc<TexImage> {
    let size = 32usize;
    let mut pix = Vec::with_capacity(size * size);
    for y in 0..size {
        for x in 0..size {
            let is_edge = x == 0 || y == 0;
            let is_mid = x == size / 2 || y == size / 2;
            let v = if is_edge {
                86
            } else if is_mid {
                64
            } else {
                50
            };
            pix.push(Texel {
                r: v,
                g: v + 4,
                b: v + 10,
                a: 255,
            });
        }
    }
    Arc::new(TexImage {
        w: size,
        h: size,
        pix,
        has_transparent: false,
        has_translucent: false,
        mips: Mips::default(),
    })
}

#[inline]
fn clip_tri_near(
    v0: ClipVert,
    v1: ClipVert,
    v2: ClipVert,
    near: f32,
    out: &mut [ClipVert; 4],
) -> usize {
    let input = [v0, v1, v2];
    let mut count = 0usize;
    for i in 0..3 {
        let a = input[i];
        let b = input[(i + 1) % 3];
        let a_in = a.cz >= near;
        let b_in = b.cz >= near;
        if a_in {
            out[count] = a;
            count += 1;
        }
        if a_in != b_in {
            let t = (near - a.cz) / (b.cz - a.cz);
            out[count] = ClipVert {
                cx: a.cx + (b.cx - a.cx) * t,
                cy: a.cy + (b.cy - a.cy) * t,
                cz: near,
                u: a.u + (b.u - a.u) * t,
                v: a.v + (b.v - a.v) * t,
            };
            count += 1;
        }
    }
    count
}

/// Texel columns or rows a triangle owns: a pixel centre on its very edge must not read the
/// neighbour in the atlas.
fn texel_span(coord_z: &[f32; 3], iz: &[f32; 3], size: usize) -> (usize, usize) {
    const EDGE: f32 = 1e-3;
    let at = |k: usize| (coord_z[k] / iz[k]).clamp(0.0, 1.0) * size as f32;
    let (a, b, c) = (at(0), at(1), at(2));
    let last = size.saturating_sub(1);
    let first = ((a.min(b).min(c) + EDGE) as usize).min(last);
    let end = (a.max(b).max(c) - EDGE).ceil().max(1.0) as usize - 1;
    (first, end.clamp(first, last))
}

#[allow(clippy::too_many_arguments)]
fn rasterize_opaque_tri(
    x: [f32; 3],
    y: [f32; 3],
    iz: [f32; 3],
    uz: [f32; 3],
    vz: [f32; 3],
    area: f32,
    light: [f32; 3],
    tex: &TexImage,
    emissive_tex: Option<&TexImage>,
    plane: &impl DepthRule,
    scratch: &mut FrameScratch,
) {
    let w = scratch.w as i32;
    let h = scratch.h as i32;
    let min_x = (x[0].min(x[1]).min(x[2]).floor() as i32).clamp(0, w - 1);
    let max_x = (x[0].max(x[1]).max(x[2]).ceil() as i32).clamp(0, w - 1);
    let min_y = (y[0].min(y[1]).min(y[2]).floor() as i32).clamp(0, h - 1);
    let max_y = (y[0].max(y[1]).max(y[2]).ceil() as i32).clamp(0, h - 1);
    if min_x > max_x || min_y > max_y {
        return;
    }

    let inv_area = 1.0 / area;
    let a0 = (y[2] - y[1]) * inv_area;
    let b0 = (x[1] - x[2]) * inv_area;
    let a1 = (y[0] - y[2]) * inv_area;
    let b1 = (x[2] - x[0]) * inv_area;
    let a2 = (y[1] - y[0]) * inv_area;
    let b2 = (x[0] - x[1]) * inv_area;

    let sx0 = min_x as f32 + 0.5;
    let sy0 = min_y as f32 + 0.5;
    let mut w0_row = ((sx0 - x[1]) * (y[2] - y[1]) - (sy0 - y[1]) * (x[2] - x[1])) * inv_area;
    let mut w1_row = ((sx0 - x[2]) * (y[0] - y[2]) - (sy0 - y[2]) * (x[0] - x[2])) * inv_area;
    let mut w2_row = ((sx0 - x[0]) * (y[1] - y[0]) - (sy0 - y[0]) * (x[1] - x[0])) * inv_area;

    let diz_dx = a0 * iz[0] + a1 * iz[1] + a2 * iz[2];
    let diz_dy = b0 * iz[0] + b1 * iz[1] + b2 * iz[2];
    let duz_dx = a0 * uz[0] + a1 * uz[1] + a2 * uz[2];
    let duz_dy = b0 * uz[0] + b1 * uz[1] + b2 * uz[2];
    let dvz_dx = a0 * vz[0] + a1 * vz[1] + a2 * vz[2];
    let dvz_dy = b0 * vz[0] + b1 * vz[1] + b2 * vz[2];

    let mut iz_row = w0_row * iz[0] + w1_row * iz[1] + w2_row * iz[2];
    let mut uz_row = w0_row * uz[0] + w1_row * uz[1] + w2_row * uz[2];
    let mut vz_row = w0_row * vz[0] + w1_row * vz[1] + w2_row * vz[2];

    let tex_w = tex.w as f32;
    let tex_h = tex.h as f32;
    let (tx_min, tx_max) = texel_span(&uz, &iz, tex.w);
    let (ty_min, ty_max) = texel_span(&vz, &iz, tex.h);
    let tex_w_usize = tex.w;
    let tex_pix = &tex.pix;
    let has_cutout = tex.has_transparent;
    let stride = scratch.w;

    if let Some(etex) = emissive_tex {
        let ew = etex.w as f32;
        let eh = etex.h as f32;
        let ew_max = etex.w.saturating_sub(1);
        let eh_max = etex.h.saturating_sub(1);
        let ew_usize = etex.w;
        let epix = &etex.pix;
        for py in min_y..=max_y {
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let mut cur_iz = iz_row;
            let mut cur_uz = uz_row;
            let mut cur_vz = vz_row;
            let row_base = py as usize * stride;
            for px in min_x..=max_x {
                if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                    let idx = row_base + px as usize;
                    let stored = plane.stored(cur_iz, px, py);
                    if plane.wins(stored, scratch.depth[idx]) {
                        let z = 1.0 / cur_iz;
                        let u = (cur_uz * z).clamp(0.0, 1.0);
                        let v = (cur_vz * z).clamp(0.0, 1.0);
                        let tx = ((u * tex_w) as usize).clamp(tx_min, tx_max);
                        let ty = ((v * tex_h) as usize).clamp(ty_min, ty_max);
                        let txl = tex_pix[ty * tex_w_usize + tx];
                        let ex = ((u * ew) as usize).min(ew_max);
                        let ey = ((v * eh) as usize).min(eh_max);
                        let etxl = epix[ey * ew_usize + ex];
                        let base_vis = !has_cutout || txl.a >= 128;
                        if base_vis || etxl.a >= 128 {
                            scratch.depth[idx] = stored;
                            if let Some(painter) = plane.painter() {
                                scratch.painters[idx] = painter;
                            }
                            if !base_vis || etxl.a == 255 {
                                scratch.color[idx] = [etxl.r, etxl.g, etxl.b, 255];
                            } else {
                                let mut r = ((txl.r as f32) * light[0]).clamp(0.0, 255.0);
                                let mut g = ((txl.g as f32) * light[1]).clamp(0.0, 255.0);
                                let mut b = ((txl.b as f32) * light[2]).clamp(0.0, 255.0);
                                if etxl.a > 0 {
                                    let ea = etxl.a as f32 / 255.0;
                                    let inv = 1.0 - ea;
                                    r = r * inv + etxl.r as f32 * ea;
                                    g = g * inv + etxl.g as f32 * ea;
                                    b = b * inv + etxl.b as f32 * ea;
                                }
                                scratch.color[idx] = [
                                    r.clamp(0.0, 255.0) as u8,
                                    g.clamp(0.0, 255.0) as u8,
                                    b.clamp(0.0, 255.0) as u8,
                                    255,
                                ];
                            }
                        }
                    }
                }
                w0 += a0;
                w1 += a1;
                w2 += a2;
                cur_iz += diz_dx;
                cur_uz += duz_dx;
                cur_vz += dvz_dx;
            }
            w0_row += b0;
            w1_row += b1;
            w2_row += b2;
            iz_row += diz_dy;
            uz_row += duz_dy;
            vz_row += dvz_dy;
        }
        return;
    }

    for py in min_y..=max_y {
        let mut w0 = w0_row;
        let mut w1 = w1_row;
        let mut w2 = w2_row;
        let mut cur_iz = iz_row;
        let mut cur_uz = uz_row;
        let mut cur_vz = vz_row;
        let row_base = py as usize * stride;
        for px in min_x..=max_x {
            if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                let idx = row_base + px as usize;
                let stored = plane.stored(cur_iz, px, py);
                if plane.wins(stored, scratch.depth[idx]) {
                    let z = 1.0 / cur_iz;
                    let u = (cur_uz * z).clamp(0.0, 1.0);
                    let v = (cur_vz * z).clamp(0.0, 1.0);
                    let tx = ((u * tex_w) as usize).clamp(tx_min, tx_max);
                    let ty = ((v * tex_h) as usize).clamp(ty_min, ty_max);
                    let txl = tex_pix[ty * tex_w_usize + tx];
                    if !has_cutout || txl.a >= 128 {
                        scratch.depth[idx] = stored;
                        if let Some(painter) = plane.painter() {
                            scratch.painters[idx] = painter;
                        }
                        scratch.color[idx] = [
                            ((txl.r as f32) * light[0]).clamp(0.0, 255.0) as u8,
                            ((txl.g as f32) * light[1]).clamp(0.0, 255.0) as u8,
                            ((txl.b as f32) * light[2]).clamp(0.0, 255.0) as u8,
                            255,
                        ];
                    }
                }
            }
            w0 += a0;
            w1 += a1;
            w2 += a2;
            cur_iz += diz_dx;
            cur_uz += duz_dx;
            cur_vz += dvz_dx;
        }
        w0_row += b0;
        w1_row += b1;
        w2_row += b2;
        iz_row += diz_dy;
        uz_row += duz_dy;
        vz_row += dvz_dy;
    }
}

fn rasterize_translucent_tri(
    tri: &TranslucentTri,
    plane: &impl DepthRule,
    scratch: &mut FrameScratch,
) {
    let x = tri.x;
    let y = tri.y;
    let area = -((x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]));
    if area < 1e-4 {
        return;
    }
    let w = scratch.w as i32;
    let h = scratch.h as i32;
    let min_x = (x[0].min(x[1]).min(x[2]).floor() as i32).clamp(0, w - 1);
    let max_x = (x[0].max(x[1]).max(x[2]).ceil() as i32).clamp(0, w - 1);
    let min_y = (y[0].min(y[1]).min(y[2]).floor() as i32).clamp(0, h - 1);
    let max_y = (y[0].max(y[1]).max(y[2]).ceil() as i32).clamp(0, h - 1);
    if min_x > max_x || min_y > max_y {
        return;
    }

    let inv_area = 1.0 / area;
    let a0 = (y[2] - y[1]) * inv_area;
    let b0 = (x[1] - x[2]) * inv_area;
    let a1 = (y[0] - y[2]) * inv_area;
    let b1 = (x[2] - x[0]) * inv_area;
    let a2 = (y[1] - y[0]) * inv_area;
    let b2 = (x[0] - x[1]) * inv_area;

    let sx0 = min_x as f32 + 0.5;
    let sy0 = min_y as f32 + 0.5;
    let mut w0_row = ((sx0 - x[1]) * (y[2] - y[1]) - (sy0 - y[1]) * (x[2] - x[1])) * inv_area;
    let mut w1_row = ((sx0 - x[2]) * (y[0] - y[2]) - (sy0 - y[2]) * (x[0] - x[2])) * inv_area;
    let mut w2_row = ((sx0 - x[0]) * (y[1] - y[0]) - (sy0 - y[0]) * (x[1] - x[0])) * inv_area;

    let diz_dx = a0 * tri.iz[0] + a1 * tri.iz[1] + a2 * tri.iz[2];
    let diz_dy = b0 * tri.iz[0] + b1 * tri.iz[1] + b2 * tri.iz[2];
    let duz_dx = a0 * tri.uz[0] + a1 * tri.uz[1] + a2 * tri.uz[2];
    let duz_dy = b0 * tri.uz[0] + b1 * tri.uz[1] + b2 * tri.uz[2];
    let dvz_dx = a0 * tri.vz[0] + a1 * tri.vz[1] + a2 * tri.vz[2];
    let dvz_dy = b0 * tri.vz[0] + b1 * tri.vz[1] + b2 * tri.vz[2];

    let mut iz_row = w0_row * tri.iz[0] + w1_row * tri.iz[1] + w2_row * tri.iz[2];
    let mut uz_row = w0_row * tri.uz[0] + w1_row * tri.uz[1] + w2_row * tri.uz[2];
    let mut vz_row = w0_row * tri.vz[0] + w1_row * tri.vz[1] + w2_row * tri.vz[2];

    let tex = &tri.tex;
    let tex_w = tex.w as f32;
    let tex_h = tex.h as f32;
    let (tx_min, tx_max) = texel_span(&tri.uz, &tri.iz, tex.w);
    let (ty_min, ty_max) = texel_span(&tri.vz, &tri.iz, tex.h);
    let tex_w_usize = tex.w;
    let tex_pix = &tex.pix;
    let stride = scratch.w;

    for py in min_y..=max_y {
        let mut w0 = w0_row;
        let mut w1 = w1_row;
        let mut w2 = w2_row;
        let mut cur_iz = iz_row;
        let mut cur_uz = uz_row;
        let mut cur_vz = vz_row;
        let row_base = py as usize * stride;
        for px in min_x..=max_x {
            if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                let idx = row_base + px as usize;
                let stored = plane.stored(cur_iz, px, py);
                if plane.wins(stored, scratch.depth[idx]) {
                    let z = 1.0 / cur_iz;
                    let u = (cur_uz * z).clamp(0.0, 1.0);
                    let v = (cur_vz * z).clamp(0.0, 1.0);
                    let tx = ((u * tex_w) as usize).clamp(tx_min, tx_max);
                    let ty = ((v * tex_h) as usize).clamp(ty_min, ty_max);
                    let txl = tex_pix[ty * tex_w_usize + tx];
                    let etxl = tri.emissive_tex.as_deref().map(|et| {
                        let ex = ((u * et.w as f32) as usize).min(et.w.saturating_sub(1));
                        let ey = ((v * et.h as f32) as usize).min(et.h.saturating_sub(1));
                        et.pix[ey * et.w + ex]
                    });
                    let e_alpha = etxl.map_or(0, |p| p.a);
                    if txl.a > 0 || e_alpha > 0 {
                        let mut sr = ((txl.r as f32) * tri.light[0]).clamp(0.0, 255.0);
                        let mut sg = ((txl.g as f32) * tri.light[1]).clamp(0.0, 255.0);
                        let mut sb = ((txl.b as f32) * tri.light[2]).clamp(0.0, 255.0);
                        let eff_a = txl.a.max(e_alpha);
                        if let Some(ep) = etxl
                            && ep.a > 0
                        {
                            if txl.a == 0 || ep.a == 255 {
                                sr = ep.r as f32;
                                sg = ep.g as f32;
                                sb = ep.b as f32;
                            } else {
                                let ea = ep.a as f32 / 255.0;
                                let inv = 1.0 - ea;
                                sr = sr * inv + ep.r as f32 * ea;
                                sg = sg * inv + ep.g as f32 * ea;
                                sb = sb * inv + ep.b as f32 * ea;
                            }
                        }
                        if tri.glowing || eff_a == 255 {
                            scratch.depth[idx] = stored;
                            if let Some(painter) = plane.painter() {
                                scratch.painters[idx] = painter;
                            }
                        }
                        if tri.glowing {
                            let strength = eff_a as f32 / 255.0;
                            let below = scratch.color[idx];
                            let added = |light: f32, below: u8| {
                                (light * strength + f32::from(below)).min(255.0) as u8
                            };
                            scratch.color[idx] = [
                                added(sr, below[0]),
                                added(sg, below[1]),
                                added(sb, below[2]),
                                eff_a.max(below[3]),
                            ];
                        } else if eff_a == 255 {
                            scratch.color[idx] = [sr as u8, sg as u8, sb as u8, 255];
                        } else {
                            let sa = eff_a as f32 / 255.0;
                            let inv_a = 1.0 - sa;
                            let dst = scratch.color[idx];
                            let da = dst[3] as f32 / 255.0;
                            let out_a = sa + da * inv_a;
                            if out_a > 1e-6 {
                                let r = (sr * sa + dst[0] as f32 * da * inv_a) / out_a;
                                let g = (sg * sa + dst[1] as f32 * da * inv_a) / out_a;
                                let b = (sb * sa + dst[2] as f32 * da * inv_a) / out_a;
                                scratch.color[idx] = [
                                    r.clamp(0.0, 255.0) as u8,
                                    g.clamp(0.0, 255.0) as u8,
                                    b.clamp(0.0, 255.0) as u8,
                                    (out_a * 255.0).clamp(0.0, 255.0) as u8,
                                ];
                            }
                        }
                    }
                }
            }
            w0 += a0;
            w1 += a1;
            w2 += a2;
            cur_iz += diz_dx;
            cur_uz += duz_dx;
            cur_vz += dvz_dx;
        }
        w0_row += b0;
        w1_row += b1;
        w2_row += b2;
        iz_row += diz_dy;
        uz_row += duz_dy;
        vz_row += dvz_dy;
    }
}

pub fn render_weapon_contact_sheet(
    assembly: &WeaponAssembly,
    clip: Option<&BedrockClip>,
    time_s: f64,
    tile_w: u32,
    tile_h: u32,
    ssaa: u32,
    bg: BgMode,
) -> (u32, u32, Vec<u8>, bool) {
    let cfg = WeaponRenderConfig {
        overlay_clip: clip,
        ..WeaponRenderConfig::default()
    };
    render_weapon_contact_sheet_with_config(assembly, &cfg, time_s, tile_w, tile_h, ssaa, bg)
}

/// Renders a 6-view weapon contact sheet with blended animation and optional hand/player config.
pub fn render_weapon_contact_sheet_with_config(
    assembly: &WeaponAssembly,
    cfg: &WeaponRenderConfig<'_>,
    time_s: f64,
    tile_w: u32,
    tile_h: u32,
    ssaa: u32,
    bg: BgMode,
) -> (u32, u32, Vec<u8>, bool) {
    let player_assets = cfg.build_player_assets();
    let bounds = assembly.framing_bounds_at_config(cfg, &player_assets, time_s);
    let tp_bounds = assembly.thirdperson_bounds(cfg, &player_assets.rig, 0.0);
    let views = [
        WeaponView::Left,
        WeaponView::Right,
        WeaponView::IsoFl,
        WeaponView::IsoBr,
        WeaponView::Top,
        WeaponView::Ads,
    ];
    let is_rgba = bg == BgMode::Transparent;
    let tiles: Vec<(&str, Vec<u8>)> = views
        .par_iter()
        .map(|&v| {
            let (_, _, _, label) = v.angles_fov_label();
            let mut scratch = ViewScratch::new(tile_w, tile_h, ssaa, bg, v);
            let mut buf = Vec::new();
            if is_rgba {
                MeshRenderer::render_view_rgba(
                    assembly,
                    cfg,
                    &player_assets,
                    v,
                    time_s,
                    bounds,
                    tp_bounds,
                    None,
                    tile_w,
                    tile_h,
                    &mut scratch,
                    &mut buf,
                );
            } else {
                MeshRenderer::render_view_rgb(
                    assembly,
                    cfg,
                    &player_assets,
                    v,
                    time_s,
                    bounds,
                    tp_bounds,
                    None,
                    tile_w,
                    tile_h,
                    &mut scratch,
                    &mut buf,
                );
            }
            (label, buf)
        })
        .collect();

    if is_rgba {
        let (w, h, data) = compose_contact_sheet_rgba(&tiles, tile_w, tile_h, 3, [64, 72, 86, 255]);
        (w, h, data, true)
    } else {
        let border = if bg == BgMode::Light {
            [180, 188, 198]
        } else {
            [48, 56, 70]
        };
        let (w, h, data) = compose_contact_sheet_rgb(&tiles, tile_w, tile_h, 3, border);
        (w, h, data, false)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn render_weapon_filmstrip(
    assembly: &WeaponAssembly,
    clip: &BedrockClip,
    count: usize,
    view: WeaponView,
    tile_w: u32,
    tile_h: u32,
    ssaa: u32,
    bg: BgMode,
) -> (u32, u32, Vec<u8>, bool) {
    let cfg = WeaponRenderConfig {
        overlay_clip: Some(clip),
        ..WeaponRenderConfig::default()
    };
    render_weapon_filmstrip_with_config(assembly, &cfg, count, view, tile_w, tile_h, ssaa, bg)
}

/// Renders an N-frame filmstrip of weapon/player animations across any `WeaponView`.
#[allow(clippy::too_many_arguments)]
pub fn render_weapon_filmstrip_with_config(
    assembly: &WeaponAssembly,
    cfg: &WeaponRenderConfig<'_>,
    count: usize,
    view: WeaponView,
    tile_w: u32,
    tile_h: u32,
    ssaa: u32,
    bg: BgMode,
) -> (u32, u32, Vec<u8>, bool) {
    let n = count.clamp(1, 64);
    let duration = cfg.effective_duration();
    let player_assets = cfg.build_player_assets();
    let bounds = assembly.animation_framing_bounds(cfg, &player_assets);
    let tp_bounds = if cfg.shows_person(view) {
        assembly.thirdperson_bounds(cfg, &player_assets.rig, duration)
    } else {
        bounds
    };
    let is_rgba = bg == BgMode::Transparent;

    let tiles: Vec<(String, Vec<u8>)> = (0..n)
        .into_par_iter()
        .map_init(
            || ViewScratch::new(tile_w, tile_h, ssaa, bg, view),
            |scratch, i| {
                let t = if n <= 1 || duration <= 1e-6 {
                    0.0
                } else {
                    duration * (i as f64) / ((n - 1) as f64)
                };
                let mut buf = Vec::new();
                if is_rgba {
                    MeshRenderer::render_view_rgba(
                        assembly,
                        cfg,
                        &player_assets,
                        view,
                        t,
                        bounds,
                        tp_bounds,
                        None,
                        tile_w,
                        tile_h,
                        scratch,
                        &mut buf,
                    );
                } else {
                    MeshRenderer::render_view_rgb(
                        assembly,
                        cfg,
                        &player_assets,
                        view,
                        t,
                        bounds,
                        tp_bounds,
                        None,
                        tile_w,
                        tile_h,
                        scratch,
                        &mut buf,
                    );
                }
                let label = if let Some(ref sc) = cfg.scenario {
                    let f = sc.frame_at(t);
                    format!("{} t={t:.2}s", f.step_label)
                } else {
                    format!("t={t:.2}s")
                };
                (label, buf)
            },
        )
        .collect();

    let cols = if view == WeaponView::Fp3p {
        if n <= 2 { n as u32 } else { 2 }
    } else if n <= 4 {
        n as u32
    } else if n <= 12 {
        4
    } else {
        (n as f64).sqrt().ceil() as u32
    };
    let refs: Vec<(&str, Vec<u8>)> = tiles.iter().map(|(l, b)| (l.as_str(), b.clone())).collect();
    if is_rgba {
        let (w, h, data) =
            compose_contact_sheet_rgba(&refs, tile_w, tile_h, cols, [64, 72, 86, 255]);
        (w, h, data, true)
    } else {
        let border = if bg == BgMode::Light {
            [180, 188, 198]
        } else {
            [48, 56, 70]
        };
        let (w, h, data) = compose_contact_sheet_rgb(&refs, tile_w, tile_h, cols, border);
        (w, h, data, false)
    }
}

/// Renders a per-step labeled contact sheet across a simulated `ScenarioTimeline`.
#[allow(clippy::too_many_arguments)]
pub fn render_weapon_scenario_sheet(
    assembly: &WeaponAssembly,
    cfg: &WeaponRenderConfig<'_>,
    timeline: &ScenarioTimeline,
    view: WeaponView,
    tile_w: u32,
    tile_h: u32,
    ssaa: u32,
    bg: BgMode,
) -> (u32, u32, Vec<u8>, bool) {
    let player_assets = cfg.build_player_assets();
    let bounds = assembly.animation_framing_bounds(cfg, &player_assets);
    let tp_bounds = if cfg.shows_person(view) {
        assembly.thirdperson_bounds(cfg, &player_assets.rig, timeline.duration)
    } else {
        bounds
    };
    let is_rgba = bg == BgMode::Transparent;
    let steps = &timeline.steps;
    let tiles: Vec<(String, Vec<u8>)> = steps
        .par_iter()
        .map_init(
            || ViewScratch::new(tile_w, tile_h, ssaa, bg, view),
            |scratch, span| {
                let t = span.start_s + (span.end_s - span.start_s) * 0.55;
                let mut buf = Vec::new();
                if is_rgba {
                    MeshRenderer::render_view_rgba(
                        assembly,
                        cfg,
                        &player_assets,
                        view,
                        t,
                        bounds,
                        tp_bounds,
                        None,
                        tile_w,
                        tile_h,
                        scratch,
                        &mut buf,
                    );
                } else {
                    MeshRenderer::render_view_rgb(
                        assembly,
                        cfg,
                        &player_assets,
                        view,
                        t,
                        bounds,
                        tp_bounds,
                        None,
                        tile_w,
                        tile_h,
                        scratch,
                        &mut buf,
                    );
                }
                (format!("{} t={t:.2}s", span.label), buf)
            },
        )
        .collect();

    let n = tiles.len().max(1);
    let cols = if view == WeaponView::Fp3p {
        if n <= 2 { n as u32 } else { 2 }
    } else if n <= 4 {
        n as u32
    } else if n <= 12 {
        4
    } else {
        (n as f64).sqrt().ceil() as u32
    };
    let refs: Vec<(&str, Vec<u8>)> = tiles.iter().map(|(l, b)| (l.as_str(), b.clone())).collect();
    if is_rgba {
        let (w, h, data) =
            compose_contact_sheet_rgba(&refs, tile_w, tile_h, cols, [64, 72, 86, 255]);
        (w, h, data, true)
    } else {
        let border = if bg == BgMode::Light {
            [180, 188, 198]
        } else {
            [48, 56, 70]
        };
        let (w, h, data) = compose_contact_sheet_rgb(&refs, tile_w, tile_h, cols, border);
        (w, h, data, false)
    }
}

fn blend_fp_camera_basis(
    a: FirstPersonCameraBasis,
    b: FirstPersonCameraBasis,
    t: f64,
) -> FirstPersonCameraBasis {
    let u = t.clamp(0.0, 1.0);
    let eye = [
        a.eye[0] + (b.eye[0] - a.eye[0]) * u,
        a.eye[1] + (b.eye[1] - a.eye[1]) * u,
        a.eye[2] + (b.eye[2] - a.eye[2]) * u,
    ];
    let fwd = Vec3::new(
        a.forward[0] + (b.forward[0] - a.forward[0]) * u,
        a.forward[1] + (b.forward[1] - a.forward[1]) * u,
        a.forward[2] + (b.forward[2] - a.forward[2]) * u,
    )
    .normalized();
    let raw_up = Vec3::new(
        a.up[0] + (b.up[0] - a.up[0]) * u,
        a.up[1] + (b.up[1] - a.up[1]) * u,
        a.up[2] + (b.up[2] - a.up[2]) * u,
    );
    let right = Vec3::new(
        fwd.y * raw_up.z - fwd.z * raw_up.y,
        fwd.z * raw_up.x - fwd.x * raw_up.z,
        fwd.x * raw_up.y - fwd.y * raw_up.x,
    )
    .normalized();
    let up = Vec3::new(
        right.y * fwd.z - right.z * fwd.y,
        right.z * fwd.x - right.x * fwd.z,
        right.x * fwd.y - right.y * fwd.x,
    )
    .normalized();
    FirstPersonCameraBasis {
        eye,
        right: [right.x, right.y, right.z],
        up: [up.x, up.y, up.z],
        forward: [fwd.x, fwd.y, fwd.z],
    }
}

#[allow(clippy::too_many_arguments)]
pub fn render_weapon_video(
    assembly: &WeaponAssembly,
    clip: Option<&BedrockClip>,
    turntable_secs: Option<f64>,
    view: WeaponView,
    width: u32,
    height: u32,
    fps: u32,
    ssaa: u32,
    bg: BgMode,
    out_path: &Path,
) -> Result<BenchMetrics, String> {
    let cfg = WeaponRenderConfig {
        overlay_clip: clip,
        ..WeaponRenderConfig::default()
    };
    render_weapon_video_with_config(
        assembly,
        &cfg,
        turntable_secs,
        view,
        width,
        height,
        fps,
        ssaa,
        bg,
        out_path,
    )
}

/// Renders an animated weapon/player video (24-60 fps MP4/WebM/RAW) for any `WeaponView`.
#[allow(clippy::too_many_arguments)]
pub fn render_weapon_video_with_config(
    assembly: &WeaponAssembly,
    cfg: &WeaponRenderConfig<'_>,
    turntable_secs: Option<f64>,
    view: WeaponView,
    width: u32,
    height: u32,
    fps: u32,
    ssaa: u32,
    bg: BgMode,
    out_path: &Path,
) -> Result<BenchMetrics, String> {
    let t0 = Instant::now();
    let clip_duration = cfg.effective_duration();
    let timed = turntable_secs.or(cfg.duration);
    let duration = match timed {
        Some(secs) => secs.max(1.0 / f64::from(fps)),
        None if cfg.has_any_clip() => clip_duration.max(1.0 / f64::from(fps)),
        None => return Err("a video needs an animation clip, --duration or --turntable".into()),
    };
    let total_frames = ((duration * f64::from(fps)).round() as usize).max(1);
    let player_assets = cfg.build_player_assets();
    let bounds = assembly.animation_framing_bounds(cfg, &player_assets);
    let tp_bounds = if cfg.shows_person(view) {
        assembly.thirdperson_bounds(cfg, &player_assets.rig, duration)
    } else {
        bounds
    };
    let (base_yaw, _, _, _) = view.angles_fov_label();

    let mut sink = VideoSink::open(out_path, width, height, fps)?;
    let mut start = 0usize;
    while start < total_frames {
        let end = (start + FRAME_CHUNK_SIZE).min(total_frames);
        let chunk: Vec<Vec<u8>> = (start..end)
            .into_par_iter()
            .map_init(
                || ViewScratch::new(width, height, ssaa, bg, view),
                |scratch, frame_idx| {
                    let frac = (frame_idx as f64) / (total_frames as f64);
                    let time_s = if timed.is_some() {
                        frame_idx as f64 / f64::from(fps)
                    } else if total_frames > 1 {
                        duration * (frame_idx as f64) / ((total_frames - 1) as f64)
                    } else {
                        0.0
                    };
                    let yaw_override = turntable_secs.map(|_| base_yaw + 360.0 * frac);
                    let mut rgb = Vec::new();
                    MeshRenderer::render_view_rgb(
                        assembly,
                        cfg,
                        &player_assets,
                        view,
                        time_s,
                        bounds,
                        tp_bounds,
                        yaw_override,
                        width,
                        height,
                        scratch,
                        &mut rgb,
                    );
                    rgb
                },
            )
            .collect();
        for frame in &chunk {
            sink.write_frame(frame)?;
        }
        start = end;
    }
    sink.finish()?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ms_per_frame = elapsed_ms / (total_frames as f64);
    let effective_fps = if elapsed_ms > 0.0 {
        (total_frames as f64) / (elapsed_ms / 1000.0)
    } else {
        0.0
    };
    Ok(BenchMetrics {
        cube_count: assembly.total_cubes(),
        quad_count: assembly.total_quads(),
        width,
        height,
        ssaa,
        fps,
        frames: total_frames,
        total_ms: elapsed_ms,
        ms_per_frame,
        effective_fps,
        peak_rss_kb: peak_rss_kb(),
    })
}

/// Reusable per-thread raster scratch covering both single-pane and side-by-side `fp+3p` views.
pub struct ViewScratch {
    primary: FrameScratch,
    secondary: Option<FrameScratch>,
    left_buf: Vec<u8>,
    right_buf: Vec<u8>,
}

impl ViewScratch {
    /// Allocates rasterization buffers sized for `view`.
    pub fn new(out_w: u32, out_h: u32, ssaa: u32, bg: BgMode, view: WeaponView) -> Self {
        if view == WeaponView::Fp3p {
            let left_w = out_w / 2;
            let right_w = out_w.saturating_sub(left_w);
            Self {
                primary: FrameScratch::new(left_w.max(1), out_h, ssaa, bg),
                secondary: Some(FrameScratch::new(right_w.max(1), out_h, ssaa, bg)),
                left_buf: Vec::new(),
                right_buf: Vec::new(),
            }
        } else {
            Self {
                primary: FrameScratch::new(out_w, out_h, ssaa, bg),
                secondary: None,
                left_buf: Vec::new(),
                right_buf: Vec::new(),
            }
        }
    }
}

fn blit_side_by_side_rgb(
    left: &[u8],
    left_w: u32,
    right: &[u8],
    right_w: u32,
    height: u32,
    bg: BgMode,
    out: &mut Vec<u8>,
) {
    let total_w = (left_w + right_w) as usize;
    let lw = left_w as usize;
    let rw = right_w as usize;
    let h = height as usize;
    out.clear();
    out.resize(total_w * h * 3, 0);
    for y in 0..h {
        let dst_row = y * total_w * 3;
        let l_src = y * lw * 3;
        let r_src = y * rw * 3;
        out[dst_row..dst_row + lw * 3].copy_from_slice(&left[l_src..l_src + lw * 3]);
        out[dst_row + lw * 3..dst_row + total_w * 3].copy_from_slice(&right[r_src..r_src + rw * 3]);
    }
    if lw >= 2 && rw >= 2 {
        let div = if bg == BgMode::Light {
            [168u8, 176, 188]
        } else {
            [18u8, 22, 30]
        };
        for y in 0..h {
            for x in [lw - 1, lw] {
                let idx = (y * total_w + x) * 3;
                out[idx..idx + 3].copy_from_slice(&div);
            }
        }
    }
}

fn blit_side_by_side_rgba(
    left: &[u8],
    left_w: u32,
    right: &[u8],
    right_w: u32,
    height: u32,
    bg: BgMode,
    out: &mut Vec<u8>,
) {
    let total_w = (left_w + right_w) as usize;
    let lw = left_w as usize;
    let rw = right_w as usize;
    let h = height as usize;
    out.clear();
    out.resize(total_w * h * 4, 0);
    for y in 0..h {
        let dst_row = y * total_w * 4;
        let l_src = y * lw * 4;
        let r_src = y * rw * 4;
        out[dst_row..dst_row + lw * 4].copy_from_slice(&left[l_src..l_src + lw * 4]);
        out[dst_row + lw * 4..dst_row + total_w * 4].copy_from_slice(&right[r_src..r_src + rw * 4]);
    }
    if lw >= 2 && rw >= 2 && bg != BgMode::Transparent {
        let div = if bg == BgMode::Light {
            [168u8, 176, 188, 255]
        } else {
            [18u8, 22, 30, 255]
        };
        for y in 0..h {
            for x in [lw - 1, lw] {
                let idx = (y * total_w + x) * 4;
                out[idx..idx + 4].copy_from_slice(&div);
            }
        }
    }
}

pub enum VideoSink {
    RawFile(BufWriter<File>),
    RawStdout(BufWriter<io::Stdout>),
    Ffmpeg {
        child: Child,
        stdin: BufWriter<ChildStdin>,
    },
}

impl VideoSink {
    pub fn open(out_path: &Path, width: u32, height: u32, fps: u32) -> Result<Self, String> {
        if out_path == Path::new("-") {
            return Ok(Self::RawStdout(BufWriter::new(io::stdout())));
        }
        let ext = out_path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match ext.as_str() {
            "raw" => {
                let file = File::create(out_path)
                    .map_err(|e| format!("create {}: {e}", out_path.display()))?;
                Ok(Self::RawFile(BufWriter::new(file)))
            }
            "mp4" | "webm" => {
                if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
                    return Err(format!(
                        "video dimensions must be even for yuv420p, got {width}x{height}"
                    ));
                }
                let size_arg = format!("{width}x{height}");
                let fps_arg = fps.to_string();
                let mut cmd = Command::new("ffmpeg");
                cmd.args([
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    &size_arg,
                    "-r",
                    &fps_arg,
                    "-i",
                    "pipe:0",
                ]);
                if ext == "mp4" {
                    cmd.args([
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-crf",
                        "18",
                        "-preset",
                        "fast",
                        "-movflags",
                        "+faststart",
                    ]);
                } else {
                    cmd.args([
                        "-c:v",
                        "libvpx-vp9",
                        "-pix_fmt",
                        "yuv420p",
                        "-crf",
                        "24",
                        "-b:v",
                        "0",
                    ]);
                }
                cmd.arg(out_path)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped());
                let mut child = cmd
                    .spawn()
                    .map_err(|e| format!("failed to spawn ffmpeg: {e}"))?;
                let stdin = child
                    .stdin
                    .take()
                    .ok_or_else(|| "failed to open ffmpeg stdin".to_owned())?;
                Ok(Self::Ffmpeg {
                    child,
                    stdin: BufWriter::with_capacity(width as usize * height as usize * 3, stdin),
                })
            }
            _ => Err(format!(
                "unsupported video output extension for {}: use .mp4, .webm, .raw, or -",
                out_path.display()
            )),
        }
    }

    pub fn write_frame(&mut self, rgb: &[u8]) -> Result<(), String> {
        match self {
            Self::RawFile(w) => w.write_all(rgb).map_err(|e| format!("write raw: {e}")),
            Self::RawStdout(w) => w.write_all(rgb).map_err(|e| format!("write stdout: {e}")),
            Self::Ffmpeg { stdin, .. } => stdin
                .write_all(rgb)
                .map_err(|e| format!("write ffmpeg: {e}")),
        }
    }

    pub fn finish(self) -> Result<(), String> {
        match self {
            Self::RawFile(mut w) => w.flush().map_err(|e| format!("flush raw: {e}")),
            Self::RawStdout(mut w) => w.flush().map_err(|e| format!("flush stdout: {e}")),
            Self::Ffmpeg { child, mut stdin } => {
                stdin.flush().map_err(|e| format!("flush ffmpeg: {e}"))?;
                drop(stdin);
                let out = child
                    .wait_with_output()
                    .map_err(|e| format!("wait ffmpeg: {e}"))?;
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    return Err(format!(
                        "ffmpeg exited with {}: {}",
                        out.status,
                        stderr.trim()
                    ));
                }
                Ok(())
            }
        }
    }
}

pub fn encode_rgb_png(w: u32, h: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(rgb).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

pub fn encode_rgba_png(w: u32, h: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(rgba).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

pub fn write_image_output(
    out_path: &Path,
    w: u32,
    h: u32,
    pixels: &[u8],
    is_rgba: bool,
) -> Result<usize, String> {
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "png".to_owned());
    let encoded = match ext.as_str() {
        "png" => {
            if is_rgba {
                encode_rgba_png(w, h, pixels)?
            } else {
                encode_rgb_png(w, h, pixels)?
            }
        }
        "webp" => {
            if is_rgba {
                let png = encode_rgba_png(w, h, pixels)?;
                crate::webp::encode(&png, 90)?
            } else {
                crate::webp::encode_rgb(pixels, w, h, 90)?
            }
        }
        _ => {
            return Err(format!(
                "use a .png or .webp output path, got {}",
                out_path.display()
            ));
        }
    };
    std::fs::write(out_path, &encoded).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    Ok(encoded.len())
}

fn label_scale(tile_w: u32) -> u32 {
    if tile_w >= 400 { 2 } else { 1 }
}

/// Pixels from the top of a contact sheet tile to the lower edge of its label.
pub(crate) fn label_height(tile_w: u32) -> u32 {
    8 + 15 * label_scale(tile_w)
}

pub fn compose_contact_sheet_rgb(
    tiles: &[(&str, Vec<u8>)],
    tile_w: u32,
    tile_h: u32,
    cols: u32,
    border: [u8; 3],
) -> (u32, u32, Vec<u8>) {
    let cols = cols.max(1);
    let rows = (tiles.len() as u32).div_ceil(cols).max(1);
    let pad = 2u32;
    let total_w = cols * tile_w + (cols + 1) * pad;
    let total_h = rows * tile_h + (rows + 1) * pad;
    let mut canvas = vec![0u8; total_w as usize * total_h as usize * 3];
    for px in canvas.as_chunks_mut::<3>().0 {
        *px = border;
    }
    let scale = label_scale(tile_w);
    for (idx, (label, tile)) in tiles.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = pad + col * (tile_w + pad);
        let oy = pad + row * (tile_h + pad);
        for y in 0..tile_h {
            let src_start = y as usize * tile_w as usize * 3;
            let dst_start = ((oy + y) as usize * total_w as usize + ox as usize) * 3;
            canvas[dst_start..dst_start + tile_w as usize * 3]
                .copy_from_slice(&tile[src_start..src_start + tile_w as usize * 3]);
        }
        if !label.is_empty() {
            draw_label_rgb(&mut canvas, total_w, total_h, ox + 8, oy + 8, label, scale);
        }
    }
    (total_w, total_h, canvas)
}

pub fn compose_contact_sheet_rgba(
    tiles: &[(&str, Vec<u8>)],
    tile_w: u32,
    tile_h: u32,
    cols: u32,
    border: [u8; 4],
) -> (u32, u32, Vec<u8>) {
    let cols = cols.max(1);
    let rows = (tiles.len() as u32).div_ceil(cols).max(1);
    let pad = 2u32;
    let total_w = cols * tile_w + (cols + 1) * pad;
    let total_h = rows * tile_h + (rows + 1) * pad;
    let mut canvas = vec![0u8; total_w as usize * total_h as usize * 4];
    for px in canvas.as_chunks_mut::<4>().0 {
        *px = border;
    }
    let scale = label_scale(tile_w);
    for (idx, (label, tile)) in tiles.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = pad + col * (tile_w + pad);
        let oy = pad + row * (tile_h + pad);
        for y in 0..tile_h {
            let src_start = y as usize * tile_w as usize * 4;
            let dst_start = ((oy + y) as usize * total_w as usize + ox as usize) * 4;
            canvas[dst_start..dst_start + tile_w as usize * 4]
                .copy_from_slice(&tile[src_start..src_start + tile_w as usize * 4]);
        }
        if !label.is_empty() {
            draw_label_rgba(&mut canvas, total_w, total_h, ox + 8, oy + 8, label, scale);
        }
    }
    (total_w, total_h, canvas)
}

fn draw_label_rgb(buf: &mut [u8], w: u32, h: u32, x0: u32, y0: u32, text: &str, scale: u32) {
    let pad = 4 * scale;
    let glyph_adv = 6 * scale;
    let text_w = (text.chars().count() as u32) * glyph_adv;
    let box_w = text_w + pad * 2;
    let box_h = 7 * scale + pad * 2;
    for dy in 0..box_h {
        let py = y0 + dy;
        if py >= h {
            continue;
        }
        for dx in 0..box_w {
            let px = x0 + dx;
            if px >= w {
                continue;
            }
            let idx = (py as usize * w as usize + px as usize) * 3;
            buf[idx] = ((u16::from(buf[idx]) * 35 + 16 * 65) / 100) as u8;
            buf[idx + 1] = ((u16::from(buf[idx + 1]) * 35 + 20 * 65) / 100) as u8;
            buf[idx + 2] = ((u16::from(buf[idx + 2]) * 35 + 26 * 65) / 100) as u8;
        }
    }
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let gx = x0 + pad + ci as u32 * glyph_adv;
        let gy = y0 + pad;
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits >> (4 - rx)) & 1 == 0 {
                    continue;
                }
                for sy in 0..scale {
                    let py = gy + ry as u32 * scale + sy;
                    if py >= h {
                        continue;
                    }
                    for sx in 0..scale {
                        let px = gx + rx * scale + sx;
                        if px >= w {
                            continue;
                        }
                        let idx = (py as usize * w as usize + px as usize) * 3;
                        buf[idx] = 242;
                        buf[idx + 1] = 245;
                        buf[idx + 2] = 250;
                    }
                }
            }
        }
    }
}

fn draw_label_rgba(buf: &mut [u8], w: u32, h: u32, x0: u32, y0: u32, text: &str, scale: u32) {
    let pad = 4 * scale;
    let glyph_adv = 6 * scale;
    let text_w = (text.chars().count() as u32) * glyph_adv;
    let box_w = text_w + pad * 2;
    let box_h = 7 * scale + pad * 2;
    for dy in 0..box_h {
        let py = y0 + dy;
        if py >= h {
            continue;
        }
        for dx in 0..box_w {
            let px = x0 + dx;
            if px >= w {
                continue;
            }
            let idx = (py as usize * w as usize + px as usize) * 4;
            buf[idx] = 18;
            buf[idx + 1] = 22;
            buf[idx + 2] = 28;
            buf[idx + 3] = 210;
        }
    }
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let gx = x0 + pad + ci as u32 * glyph_adv;
        let gy = y0 + pad;
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits >> (4 - rx)) & 1 == 0 {
                    continue;
                }
                for sy in 0..scale {
                    let py = gy + ry as u32 * scale + sy;
                    if py >= h {
                        continue;
                    }
                    for sx in 0..scale {
                        let px = gx + rx * scale + sx;
                        if px >= w {
                            continue;
                        }
                        let idx = (py as usize * w as usize + px as usize) * 4;
                        buf[idx] = 244;
                        buf[idx + 1] = 247;
                        buf[idx + 2] = 252;
                        buf[idx + 3] = 255;
                    }
                }
            }
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_uppercase().next().unwrap_or(ch) {
        'A' | 'А' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' | 'В' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' | 'С' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' | 'Е' | 'Ё' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' | 'Н' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' | 'К' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' | 'М' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' | 'О' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' | 'Р' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' | 'Т' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' | 'Х' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'Б' => [0x1F, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x1E],
        'Г' => [0x1F, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10],
        'Д' => [0x06, 0x0A, 0x0A, 0x0A, 0x0A, 0x1F, 0x11],
        'Ж' => [0x15, 0x15, 0x0E, 0x04, 0x0E, 0x15, 0x15],
        'З' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        'И' => [0x11, 0x11, 0x13, 0x15, 0x19, 0x11, 0x11],
        'Й' => [0x0A, 0x04, 0x11, 0x13, 0x15, 0x19, 0x11],
        'Л' => [0x07, 0x09, 0x09, 0x09, 0x09, 0x09, 0x11],
        'П' => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11],
        'У' => [0x11, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        'Ф' => [0x04, 0x0E, 0x15, 0x15, 0x15, 0x0E, 0x04],
        'Ц' => [0x12, 0x12, 0x12, 0x12, 0x12, 0x1F, 0x01],
        'Ч' => [0x11, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x01],
        'Ш' => [0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x1F],
        'Щ' => [0x15, 0x15, 0x15, 0x15, 0x15, 0x1F, 0x01],
        'Ъ' => [0x18, 0x08, 0x08, 0x0E, 0x09, 0x09, 0x0E],
        'Ы' => [0x11, 0x11, 0x11, 0x1D, 0x15, 0x15, 0x1D],
        'Ь' => [0x10, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x1E],
        'Э' => [0x1E, 0x01, 0x01, 0x0F, 0x01, 0x01, 0x1E],
        'Ю' => [0x12, 0x15, 0x15, 0x1D, 0x15, 0x15, 0x12],
        'Я' => [0x0F, 0x11, 0x11, 0x0F, 0x05, 0x09, 0x11],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        _ => [0x00; 7],
    }
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t).clamp(0.0, 255.0) as u8
}

/// View selection for standalone character previews (`preview-character`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CharacterView {
    Sheet,
    Front,
    Front34,
    Left,
    Right,
    Side,
    Rear34,
    Back,
    Turntable,
    Custom(f64, f64),
}

impl CharacterView {
    /// Parses a character preview view specifier.
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "sheet" => Ok(Self::Sheet),
            "front" => Ok(Self::Front),
            "front-3/4" | "iso-fl" => Ok(Self::Front34),
            "left" => Ok(Self::Left),
            "right" => Ok(Self::Right),
            "side" => Ok(Self::Side),
            "rear-3/4" | "iso-br" => Ok(Self::Rear34),
            "back" | "rear" => Ok(Self::Back),
            "turntable" => Ok(Self::Turntable),
            other => {
                let (yaw, pitch) = parse_view_angles(
                    other,
                    "sheet, front, back, side, left, right, front-3/4, rear-3/4, turntable",
                )?;
                Ok(Self::Custom(yaw, pitch))
            }
        }
    }

    pub fn angles_label(self) -> (f64, f64, &'static str) {
        match self {
            Self::Sheet | Self::Front => (0.0, 6.0, "FRONT"),
            Self::Front34 => (38.0, 12.0, "FRONT 3/4"),
            Self::Left => (-90.0, 6.0, "LEFT"),
            Self::Right | Self::Side => (90.0, 6.0, "RIGHT"),
            Self::Rear34 => (-142.0, 12.0, "REAR 3/4"),
            Self::Back => (180.0, 6.0, "BACK"),
            Self::Turntable => (0.0, 12.0, "TURNTABLE"),
            Self::Custom(yaw, pitch) => (yaw, pitch, "CUSTOM"),
        }
    }
}

/// Configuration for standalone `preview-character` rendering.
#[derive(Clone, Default)]
pub struct CharacterRenderConfig<'a> {
    pub appearance: CharacterAppearance,
    pub player_clip: Option<&'a PlayerClip>,
    pub player_lower_clip: Option<&'a PlayerClip>,
    pub floor: bool,
    pub fov: Option<f64>,
}

impl CharacterRenderConfig<'_> {
    /// Returns the character animation duration in seconds (0.0 if static).
    pub fn duration(&self) -> f64 {
        self.player_clip.map_or(0.0, |c| c.length)
    }

    fn bounds_for_duration(&self, assets: &PlayerRenderAssets, duration_s: f64) -> Aabb {
        let samples = if duration_s > 1e-6 { 13usize } else { 1usize };
        let mut acc = assets.character_bounds(&evaluate_player_pose(
            self.player_clip,
            self.player_lower_clip,
            0.0,
        ));
        for i in 1..samples {
            let t = duration_s * (i as f64) / ((samples - 1) as f64);
            let pose = evaluate_player_pose(self.player_clip, self.player_lower_clip, t);
            acc = acc.union(assets.character_bounds(&pose));
        }
        acc
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_character_frame(
    assets: &PlayerRenderAssets,
    cfg: &CharacterRenderConfig<'_>,
    time_s: f64,
    bounds: Aabb,
    yaw_deg: f64,
    pitch_deg: f64,
    out_w: u32,
    out_h: u32,
    scratch: &mut FrameScratch,
) {
    scratch.clear();
    let fov = cfg.fov.unwrap_or(36.0);
    let cam = StudioCam::from_bounds(bounds, yaw_deg, pitch_deg, fov, out_w, out_h, 0.14);
    let lights = StudioLights::for_camera(&cam);
    if cfg.floor {
        MeshRenderer::rasterize_studio_floor(bounds, 0.0, scratch.bg, &cam, &lights, scratch);
    }
    let pose = evaluate_player_pose(cfg.player_clip, cfg.player_lower_clip, time_s);
    MeshRenderer::rasterize_character_3p(
        assets,
        &pose,
        &Affine3x4::IDENTITY,
        &cam,
        &lights,
        scratch,
    );
    MeshRenderer::flush_translucent(scratch);
}

/// Renders a 6-view studio turnaround sheet (`FRONT`, `FRONT 3/4`, `LEFT`, `RIGHT`, `REAR 3/4`, `BACK`).
pub fn render_character_sheet(
    cfg: &CharacterRenderConfig<'_>,
    time_s: f64,
    tile_w: u32,
    tile_h: u32,
    ssaa: u32,
    bg: BgMode,
) -> (u32, u32, Vec<u8>, bool) {
    let assets = PlayerRenderAssets::from_appearance(&cfg.appearance);
    let pose = evaluate_player_pose(cfg.player_clip, cfg.player_lower_clip, time_s);
    let bounds = assets.character_bounds(&pose);
    let views = [
        CharacterView::Front,
        CharacterView::Front34,
        CharacterView::Left,
        CharacterView::Right,
        CharacterView::Rear34,
        CharacterView::Back,
    ];
    let is_rgba = bg == BgMode::Transparent;
    let tiles: Vec<(&str, Vec<u8>)> = views
        .par_iter()
        .map(|&v| {
            let (yaw, pitch, label) = v.angles_label();
            let mut scratch = FrameScratch::new(tile_w, tile_h, ssaa, bg);
            rasterize_character_frame(
                &assets,
                cfg,
                time_s,
                bounds,
                yaw,
                pitch,
                tile_w,
                tile_h,
                &mut scratch,
            );
            let mut buf = Vec::new();
            if is_rgba {
                scratch.downsample_rgba(&mut buf);
            } else {
                scratch.downsample_rgb(&mut buf);
            }
            (label, buf)
        })
        .collect();

    if is_rgba {
        let (w, h, data) = compose_contact_sheet_rgba(&tiles, tile_w, tile_h, 3, [64, 72, 86, 255]);
        (w, h, data, true)
    } else {
        let border = if bg == BgMode::Light {
            [180, 188, 198]
        } else {
            [48, 56, 70]
        };
        let (w, h, data) = compose_contact_sheet_rgb(&tiles, tile_w, tile_h, 3, border);
        (w, h, data, false)
    }
}

/// Renders a single character frame at `view` and `time_s`.
#[allow(clippy::too_many_arguments)]
pub fn render_character_single(
    cfg: &CharacterRenderConfig<'_>,
    view: CharacterView,
    time_s: f64,
    width: u32,
    height: u32,
    ssaa: u32,
    bg: BgMode,
) -> (u32, u32, Vec<u8>, bool) {
    let assets = PlayerRenderAssets::from_appearance(&cfg.appearance);
    let pose = evaluate_player_pose(cfg.player_clip, cfg.player_lower_clip, time_s);
    let bounds = assets.character_bounds(&pose);
    let (yaw, pitch, _) = view.angles_label();
    let mut scratch = FrameScratch::new(width, height, ssaa, bg);
    rasterize_character_frame(
        &assets,
        cfg,
        time_s,
        bounds,
        yaw,
        pitch,
        width,
        height,
        &mut scratch,
    );
    let is_rgba = bg == BgMode::Transparent;
    let mut buf = Vec::new();
    if is_rgba {
        scratch.downsample_rgba(&mut buf);
    } else {
        scratch.downsample_rgb(&mut buf);
    }
    (width, height, buf, is_rgba)
}

/// Renders an animated or 360-degree turntable video of a character (`preview-character`).
#[allow(clippy::too_many_arguments)]
pub fn render_character_video(
    cfg: &CharacterRenderConfig<'_>,
    view: CharacterView,
    turntable: bool,
    duration_override: Option<f64>,
    width: u32,
    height: u32,
    fps: u32,
    ssaa: u32,
    bg: BgMode,
    out_path: &Path,
) -> Result<BenchMetrics, String> {
    let t0 = Instant::now();
    let do_turntable = turntable || view == CharacterView::Turntable;
    let clip_dur = cfg.duration();
    let duration = match duration_override {
        Some(d) => d.max(1.0 / f64::from(fps)),
        None if clip_dur > 1e-6 => clip_dur,
        None if do_turntable => 3.0,
        None => return Err("character video requires --player-anim or --turntable".into()),
    };
    let total_frames = ((duration * f64::from(fps)).round() as usize).max(1);
    let assets = PlayerRenderAssets::from_appearance(&cfg.appearance);
    let bounds = cfg.bounds_for_duration(&assets, duration);
    let (base_yaw, pitch, _) = view.angles_label();

    let mut sink = VideoSink::open(out_path, width, height, fps)?;
    let mut start = 0usize;
    while start < total_frames {
        let end = (start + FRAME_CHUNK_SIZE).min(total_frames);
        let chunk: Vec<Vec<u8>> = (start..end)
            .into_par_iter()
            .map_init(
                || FrameScratch::new(width, height, ssaa, bg),
                |scratch, frame_idx| {
                    let frac = (frame_idx as f64) / (total_frames as f64);
                    let time_s = if do_turntable {
                        frame_idx as f64 / f64::from(fps)
                    } else if total_frames > 1 {
                        duration * (frame_idx as f64) / ((total_frames - 1) as f64)
                    } else {
                        0.0
                    };
                    let yaw = if do_turntable {
                        base_yaw + 360.0 * frac
                    } else {
                        base_yaw
                    };
                    rasterize_character_frame(
                        &assets, cfg, time_s, bounds, yaw, pitch, width, height, scratch,
                    );
                    let mut rgb = Vec::new();
                    scratch.downsample_rgb(&mut rgb);
                    rgb
                },
            )
            .collect();
        for frame in &chunk {
            sink.write_frame(frame)?;
        }
        start = end;
    }
    sink.finish()?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(BenchMetrics {
        cube_count: 6 + assets
            .wearables
            .iter()
            .map(|w| w.model.total_cubes)
            .sum::<usize>(),
        quad_count: 36
            + assets
                .wearables
                .iter()
                .map(|w| w.model.total_quads)
                .sum::<usize>(),
        width,
        height,
        ssaa,
        fps,
        frames: total_frames,
        total_ms: elapsed_ms,
        ms_per_frame: elapsed_ms / total_frames as f64,
        effective_fps: if elapsed_ms > 0.0 {
            total_frames as f64 / (elapsed_ms / 1000.0)
        } else {
            0.0
        },
        peak_rss_kb: peak_rss_kb(),
    })
}

/// View selection for Java 3D/2D item previews (`preview-item`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ItemView {
    Sheet,
    Gui,
    FirstPerson,
    ThirdPerson,
    Fp3p,
    Ground,
    Fixed,
    Head,
    Custom(f64, f64),
}

impl ItemView {
    /// Parses an item preview view specifier.
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "sheet" => Ok(Self::Sheet),
            "gui" | "slot" => Ok(Self::Gui),
            "firstperson" | "fp" | "1p" => Ok(Self::FirstPerson),
            "thirdperson" | "3p" | "tp" => Ok(Self::ThirdPerson),
            "fp+3p" | "fp3p" | "both" => Ok(Self::Fp3p),
            "ground" => Ok(Self::Ground),
            "fixed" => Ok(Self::Fixed),
            "head" => Ok(Self::Head),
            side @ ("left" | "right" | "front" | "back") => {
                let (yaw, pitch, _, _) = WeaponView::parse(side)?.angles_fov_label();
                Ok(Self::Custom(yaw, pitch))
            }
            other => {
                let (yaw, pitch) = parse_view_angles(
                    other,
                    "sheet, gui, firstperson, thirdperson, left, right, front, back, fp+3p, ground, fixed, head",
                )?;
                Ok(Self::Custom(yaw, pitch))
            }
        }
    }
}

/// Textured quad batch extracted from a Java `BakedItem` model.
pub struct ItemQuadBatch {
    pub texture: Arc<TexImage>,
    pub tint: [f32; 3],
    pub emissive: bool,
    pub quads: Vec<BedrockQuad>,
}

/// Pre-converted Java item mesh ready for fast software rasterization across all display modes.
pub struct ItemRenderMesh {
    pub item: Arc<BakedItem>,
    pub batches: Vec<ItemQuadBatch>,
    pub local_bounds: Aabb,
    pub total_quads: usize,
}

impl ItemRenderMesh {
    /// Converts a resolved Java `BakedItem` (3D elements, 2D extruded sprites, or OBJ triangles)
    /// into textured quad batches.
    pub fn from_baked_item(item: Arc<BakedItem>, tint_override: Option<[f32; 3]>) -> Self {
        let mut batches: Vec<ItemQuadBatch> = Vec::new();
        let mut key_map: FxHashMap<(usize, [u32; 3], bool), usize> = FxHashMap::default();
        let mut bounds: Option<Aabb> = None;
        let mut total_quads = 0usize;

        for (index, elem) in item.model.elements.iter().enumerate() {
            let fwd = if elem.has_rot {
                elem.inv_mat.invert().unwrap_or(Affine3x4::IDENTITY)
            } else {
                Affine3x4::IDENTITY
            };
            let b = elem.box_aabb;
            let flat_x = (b.max_x - b.min_x).abs() < 1e-6;
            let flat_y = (b.max_y - b.min_y).abs() < 1e-6;
            let flat_z = (b.max_z - b.min_z).abs() < 1e-6;
            let double_sided = flat_x || flat_y || flat_z;

            struct ItemFaceSpec {
                fi: usize,
                corners: [[f64; 3]; 4],
                normal: [f64; 3],
                has_area: bool,
            }

            let face_specs = [
                ItemFaceSpec {
                    fi: FACE_DOWN,
                    corners: [
                        [b.min_x, b.min_y, b.max_z],
                        [b.min_x, b.min_y, b.min_z],
                        [b.max_x, b.min_y, b.min_z],
                        [b.max_x, b.min_y, b.max_z],
                    ],
                    normal: [0.0, -1.0, 0.0],
                    has_area: !flat_x && !flat_z,
                },
                ItemFaceSpec {
                    fi: FACE_UP,
                    corners: [
                        [b.min_x, b.max_y, b.min_z],
                        [b.min_x, b.max_y, b.max_z],
                        [b.max_x, b.max_y, b.max_z],
                        [b.max_x, b.max_y, b.min_z],
                    ],
                    normal: [0.0, 1.0, 0.0],
                    has_area: !flat_x && !flat_z,
                },
                ItemFaceSpec {
                    fi: FACE_NORTH,
                    corners: [
                        [b.max_x, b.max_y, b.min_z],
                        [b.max_x, b.min_y, b.min_z],
                        [b.min_x, b.min_y, b.min_z],
                        [b.min_x, b.max_y, b.min_z],
                    ],
                    normal: [0.0, 0.0, -1.0],
                    has_area: !flat_x && !flat_y,
                },
                ItemFaceSpec {
                    fi: FACE_SOUTH,
                    corners: [
                        [b.min_x, b.max_y, b.max_z],
                        [b.min_x, b.min_y, b.max_z],
                        [b.max_x, b.min_y, b.max_z],
                        [b.max_x, b.max_y, b.max_z],
                    ],
                    normal: [0.0, 0.0, 1.0],
                    has_area: !flat_x && !flat_y,
                },
                ItemFaceSpec {
                    fi: FACE_WEST,
                    corners: [
                        [b.min_x, b.max_y, b.min_z],
                        [b.min_x, b.min_y, b.min_z],
                        [b.min_x, b.min_y, b.max_z],
                        [b.min_x, b.max_y, b.max_z],
                    ],
                    normal: [-1.0, 0.0, 0.0],
                    has_area: !flat_y && !flat_z,
                },
                ItemFaceSpec {
                    fi: FACE_EAST,
                    corners: [
                        [b.max_x, b.max_y, b.max_z],
                        [b.max_x, b.min_y, b.max_z],
                        [b.max_x, b.min_y, b.min_z],
                        [b.max_x, b.max_y, b.min_z],
                    ],
                    normal: [1.0, 0.0, 0.0],
                    has_area: !flat_y && !flat_z,
                },
            ];

            for ItemFaceSpec {
                fi,
                corners,
                normal,
                has_area,
            } in face_specs
            {
                if !has_area {
                    continue;
                }
                let face = &elem.faces[fi];
                if !face.present {
                    continue;
                }
                let Some(ref tex) = face.tex else {
                    continue;
                };
                let mut verts = [[0.0f32; 3]; 4];
                let mut uvs = [[0.0f32; 2]; 4];
                for (ci, c) in corners.iter().enumerate() {
                    uvs[ci] = face.uv_at(fi, c[0], c[1], c[2], &b);
                    let (wx, wy, wz) = if elem.has_rot {
                        fwd.apply_point(c[0], c[1], c[2])
                    } else {
                        (c[0], c[1], c[2])
                    };
                    verts[ci] = [wx as f32, wy as f32, wz as f32];
                    let pt = Aabb::new(wx, wy, wz, wx, wy, wz);
                    bounds = Some(bounds.map_or(pt, |cur| cur.union(pt)));
                }
                let (nx, ny, nz) = if elem.has_rot {
                    elem.fwd_rot.apply_normal(normal[0], normal[1], normal[2])
                } else {
                    (normal[0], normal[1], normal[2])
                };
                let tint = if face.tint_index.is_some()
                    && let Some(ov) = tint_override
                {
                    ov
                } else {
                    face.tint
                };
                let emissive = face.emissive || !face.shade;
                let key = (
                    Arc::as_ptr(tex) as usize,
                    [tint[0].to_bits(), tint[1].to_bits(), tint[2].to_bits()],
                    emissive,
                );
                let batch_idx = *key_map.entry(key).or_insert_with(|| {
                    let idx = batches.len();
                    batches.push(ItemQuadBatch {
                        texture: Arc::clone(tex),
                        tint,
                        emissive,
                        quads: Vec::new(),
                    });
                    idx
                });
                batches[batch_idx].quads.push(BedrockQuad {
                    verts,
                    uvs,
                    normal: [nx as f32, ny as f32, nz as f32],
                    double_sided,
                    cube: index as u16,
                });
                total_quads += 1;
            }
        }

        for tri in &item.model.tris {
            let Some(ref tex) = tri.tex else {
                continue;
            };
            let verts = [
                [tri.v0[0] as f32, tri.v0[1] as f32, tri.v0[2] as f32],
                [tri.v1[0] as f32, tri.v1[1] as f32, tri.v1[2] as f32],
                [tri.v2[0] as f32, tri.v2[1] as f32, tri.v2[2] as f32],
                [tri.v2[0] as f32, tri.v2[1] as f32, tri.v2[2] as f32],
            ];
            for v in [tri.v0, tri.v1, tri.v2] {
                let pt = Aabb::new(v[0], v[1], v[2], v[0], v[1], v[2]);
                bounds = Some(bounds.map_or(pt, |cur| cur.union(pt)));
            }
            let emissive = tri.emissive || !tri.shade;
            let key = (
                Arc::as_ptr(tex) as usize,
                [
                    tri.tint[0].to_bits(),
                    tri.tint[1].to_bits(),
                    tri.tint[2].to_bits(),
                ],
                emissive,
            );
            let batch_idx = *key_map.entry(key).or_insert_with(|| {
                let idx = batches.len();
                batches.push(ItemQuadBatch {
                    texture: Arc::clone(tex),
                    tint: tri.tint,
                    emissive,
                    quads: Vec::new(),
                });
                idx
            });
            batches[batch_idx].quads.push(BedrockQuad {
                verts,
                uvs: [tri.uv0, tri.uv1, tri.uv2, tri.uv2],
                normal: [tri.n[0] as f32, tri.n[1] as f32, tri.n[2] as f32],
                double_sided: true,
                cube: 0,
            });
            total_quads += 1;
        }

        Self {
            item,
            batches,
            local_bounds: bounds.unwrap_or(Aabb::UNIT),
            total_quads,
        }
    }

    /// Computes item transform for `display_mode` centered around the model's `(0.5, 0.5, 0.5)` origin.
    pub fn display_root(&self, display_mode: &str) -> Affine3x4 {
        self.item
            .display_matrix(display_mode)
            .mul(&Affine3x4::translation(-0.5, -0.5, -0.5))
    }

    /// Computes transformed bounds for a given world matrix.
    pub fn bounds_with_root(&self, root: &Affine3x4) -> Aabb {
        self.local_bounds.transform(root)
    }
}

/// Configuration for `preview-item` rendering including character appearance for 1P/3P/head views.
#[derive(Clone, Default)]
pub struct ItemRenderConfig<'a> {
    pub appearance: CharacterAppearance,
    pub player_clip: Option<&'a PlayerClip>,
    pub player_lower_clip: Option<&'a PlayerClip>,
    pub fov: Option<f64>,
    pub floor: bool,
}

pub(crate) fn rasterize_item_mesh(
    mesh: &ItemRenderMesh,
    root: &Affine3x4,
    cam: &StudioCam,
    lights: &StudioLights,
    scratch: &mut FrameScratch,
) {
    for batch in &mesh.batches {
        MeshRenderer::rasterize_bone_quads_ex(
            &batch.quads,
            root,
            &batch.texture,
            cam,
            lights,
            batch.emissive,
            None,
            batch.tint,
            scratch,
        );
    }
}

fn draw_gui_slot_backdrop(scratch: &mut FrameScratch) {
    if scratch.bg == BgMode::Transparent {
        return;
    }
    let w = scratch.w;
    let h = scratch.h;
    let side = (w.min(h) as f32 * 0.84) as usize;
    let x0 = w.saturating_sub(side) / 2;
    let y0 = h.saturating_sub(side) / 2;
    let x1 = (x0 + side).min(w);
    let y1 = (y0 + side).min(h);
    let border = (side / 28).max(2);
    let (fill, top_left, bot_right) = if scratch.bg == BgMode::Light {
        (
            [198u8, 202, 208, 255],
            [148, 152, 160, 255],
            [238, 240, 244, 255],
        )
    } else {
        ([54u8, 60, 72, 255], [32, 36, 44, 255], [88, 96, 112, 255])
    };
    for y in y0..y1 {
        let row = y * w;
        for x in x0..x1 {
            let in_top = y < y0 + border;
            let in_left = x < x0 + border;
            let in_bot = y + border >= y1;
            let in_right = x + border >= x1;
            scratch.color[row + x] = if in_top || in_left {
                top_left
            } else if in_bot || in_right {
                bot_right
            } else {
                fill
            };
        }
    }
}

/// The item in the hand of the player, framed by everything the clip reaches.
#[allow(clippy::too_many_arguments)]
fn rasterize_item_holder(
    mesh: &ItemRenderMesh,
    cfg: &ItemRenderConfig<'_>,
    player_assets: &PlayerRenderAssets,
    (yaw, pitch): (f64, f64),
    time_s: f64,
    out_w: u32,
    out_h: u32,
    scratch: &mut FrameScratch,
) {
    let held = |t: f64| {
        let pose = evaluate_item_holding_pose(cfg.player_clip, cfg.player_lower_clip, t);
        let root = pose
            .right_hand_item_mount
            .mul(&mesh.display_root("thirdperson_righthand"));
        (pose, root)
    };
    let length = cfg.player_clip.map_or(0.0, |c| c.length);
    let bounds = (0..13)
        .map(|i| held(length * f64::from(i) / 12.0))
        .map(|(pose, root)| {
            player_assets
                .character_bounds(&pose)
                .union(mesh.bounds_with_root(&root))
        })
        .reduce(Aabb::union)
        .unwrap_or(Aabb::UNIT);
    let cam = StudioCam::from_bounds(
        bounds,
        yaw,
        pitch,
        cfg.fov.unwrap_or(38.0),
        out_w,
        out_h,
        0.08,
    );
    let lights = StudioLights::for_camera(&cam);
    if cfg.floor {
        MeshRenderer::rasterize_studio_floor(bounds, 0.0, scratch.bg, &cam, &lights, scratch);
    }
    let (pose, root) = held(time_s);
    MeshRenderer::rasterize_character_3p(
        player_assets,
        &pose,
        &Affine3x4::IDENTITY,
        &cam,
        &lights,
        scratch,
    );
    rasterize_item_mesh(mesh, &root, &cam, &lights, scratch);
    MeshRenderer::flush_translucent(scratch);
}

#[allow(clippy::too_many_arguments)]
fn rasterize_item_single_view(
    mesh: &ItemRenderMesh,
    cfg: &ItemRenderConfig<'_>,
    player_assets: &PlayerRenderAssets,
    view: ItemView,
    time_s: f64,
    yaw_override: Option<f64>,
    out_w: u32,
    out_h: u32,
    scratch: &mut FrameScratch,
) {
    scratch.clear();
    match view {
        ItemView::Gui => {
            draw_gui_slot_backdrop(scratch);
            let gui_root = mesh.display_root("gui");
            let b = mesh.bounds_with_root(&gui_root);
            let max_xy = b
                .min_x
                .abs()
                .max(b.max_x.abs())
                .max(b.min_y.abs())
                .max(b.max_y.abs());
            let half_extent = (max_xy * 1.16).max(0.58);
            let cam = StudioCam::ortho_gui(half_extent, out_w, out_h);
            let lights = StudioLights::for_camera(&cam);
            rasterize_item_mesh(mesh, &gui_root, &cam, &lights, scratch);
            MeshRenderer::flush_translucent(scratch);
        }
        ItemView::FirstPerson => {
            let fov = cfg.fov.unwrap_or(70.0);
            let cam = StudioCam::from_basis(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                fov,
                out_w,
                out_h,
            );
            let lights = StudioLights::for_camera(&cam);
            let item_root = Affine3x4::translation(0.56, -0.52, -0.72)
                .mul(&mesh.display_root("firstperson_righthand"));
            rasterize_item_mesh(mesh, &item_root, &cam, &lights, scratch);

            let hand_mat = Affine3x4::translation(0.56, -0.52, -0.72)
                .mul(&Affine3x4::from_axis_angle(
                    0.0,
                    1.0,
                    0.0,
                    15.0f64.to_radians(),
                ))
                .mul(&Affine3x4::from_axis_angle(
                    1.0,
                    0.0,
                    0.0,
                    (-62.0f64).to_radians(),
                ))
                .mul(&Affine3x4::from_axis_angle(
                    0.0,
                    0.0,
                    1.0,
                    (-12.0f64).to_radians(),
                ))
                .mul(&Affine3x4::translation(0.375, -0.68, 0.08));
            MeshRenderer::rasterize_fp_hand(player_assets, true, &hand_mat, &cam, &lights, scratch);
            MeshRenderer::flush_translucent(scratch);
        }
        ItemView::ThirdPerson => {
            let angles = (yaw_override.unwrap_or(38.0), 14.0);
            rasterize_item_holder(
                mesh,
                cfg,
                player_assets,
                angles,
                time_s,
                out_w,
                out_h,
                scratch,
            );
        }
        ItemView::Custom(yaw, pitch) if cfg.player_clip.is_some() => {
            let angles = (yaw_override.unwrap_or(yaw), pitch);
            rasterize_item_holder(
                mesh,
                cfg,
                player_assets,
                angles,
                time_s,
                out_w,
                out_h,
                scratch,
            );
        }
        ItemView::Head => {
            let pose = evaluate_player_pose(cfg.player_clip, cfg.player_lower_clip, time_s);
            let head_item_root = pose
                .head
                .mul(&Affine3x4::translation(0.0, -0.25, 0.0))
                .mul(&Affine3x4::scale(-0.625, -0.625, 0.625))
                .mul(&mesh.display_root("head"));
            let bounds = player_assets
                .character_bounds(&pose)
                .union(mesh.bounds_with_root(&head_item_root));
            let yaw = yaw_override.unwrap_or(32.0);
            let cam = StudioCam::from_bounds(
                bounds,
                yaw,
                10.0,
                cfg.fov.unwrap_or(36.0),
                out_w,
                out_h,
                0.14,
            );
            let lights = StudioLights::for_camera(&cam);
            if cfg.floor {
                MeshRenderer::rasterize_studio_floor(
                    bounds, 0.0, scratch.bg, &cam, &lights, scratch,
                );
            }
            MeshRenderer::rasterize_character_3p(
                player_assets,
                &pose,
                &Affine3x4::IDENTITY,
                &cam,
                &lights,
                scratch,
            );
            rasterize_item_mesh(mesh, &head_item_root, &cam, &lights, scratch);
            MeshRenderer::flush_translucent(scratch);
        }
        ItemView::Ground => {
            let base = mesh.display_root("ground");
            let base_bounds = mesh.bounds_with_root(&base);
            let lift = (0.18 - base_bounds.min_y).max(0.0);
            let root = Affine3x4::translation(0.0, lift, 0.0).mul(&base);
            let bounds = mesh.bounds_with_root(&root);
            let yaw = yaw_override.unwrap_or(-42.0);
            let cam = StudioCam::from_bounds(
                bounds,
                yaw,
                22.0,
                cfg.fov.unwrap_or(36.0),
                out_w,
                out_h,
                0.18,
            );
            let lights = StudioLights::for_camera(&cam);
            if cfg.floor || scratch.bg != BgMode::Transparent {
                MeshRenderer::rasterize_studio_floor(
                    bounds, 0.0, scratch.bg, &cam, &lights, scratch,
                );
            }
            rasterize_item_mesh(mesh, &root, &cam, &lights, scratch);
            MeshRenderer::flush_translucent(scratch);
        }
        ItemView::Fixed => {
            let root = mesh.display_root("fixed");
            let bounds = mesh.bounds_with_root(&root);
            let yaw = yaw_override.unwrap_or(180.0);
            let cam = StudioCam::from_bounds(
                bounds,
                yaw,
                0.0,
                cfg.fov.unwrap_or(34.0),
                out_w,
                out_h,
                0.14,
            );
            let lights = StudioLights::for_camera(&cam);
            rasterize_item_mesh(mesh, &root, &cam, &lights, scratch);
            MeshRenderer::flush_translucent(scratch);
        }
        ItemView::Custom(yaw, pitch) => {
            let root = Affine3x4::translation(-0.5, -0.5, -0.5);
            let bounds = mesh.bounds_with_root(&root);
            let cam = StudioCam::from_bounds(
                bounds,
                yaw_override.unwrap_or(yaw),
                pitch,
                cfg.fov.unwrap_or(36.0),
                out_w,
                out_h,
                0.14,
            );
            let lights = StudioLights::for_camera(&cam);
            rasterize_item_mesh(mesh, &root, &cam, &lights, scratch);
            MeshRenderer::flush_translucent(scratch);
        }
        ItemView::Sheet | ItemView::Fp3p => {
            let root = Affine3x4::translation(-0.5, -0.5, -0.5);
            let bounds = mesh.bounds_with_root(&root);
            let cam = StudioCam::from_bounds(
                bounds,
                yaw_override.unwrap_or(-42.0),
                22.0,
                cfg.fov.unwrap_or(36.0),
                out_w,
                out_h,
                0.14,
            );
            let lights = StudioLights::for_camera(&cam);
            rasterize_item_mesh(mesh, &root, &cam, &lights, scratch);
            MeshRenderer::flush_translucent(scratch);
        }
    }
}

/// Renders a 4-panel Java item studio sheet (`FRONT 3/4`, `REAR 3/4`, `SIDE`, `GUI SLOT`).
pub fn render_item_sheet(
    mesh: &ItemRenderMesh,
    cfg: &ItemRenderConfig<'_>,
    tile_w: u32,
    tile_h: u32,
    ssaa: u32,
    bg: BgMode,
) -> (u32, u32, Vec<u8>, bool) {
    let player_assets = PlayerRenderAssets::from_appearance(&cfg.appearance);
    let panels: [(&str, ItemView); 4] = [
        ("FRONT 3/4", ItemView::Custom(-42.0, 22.0)),
        ("REAR 3/4", ItemView::Custom(138.0, 22.0)),
        ("SIDE", ItemView::Custom(-90.0, 4.0)),
        ("GUI SLOT", ItemView::Gui),
    ];
    let is_rgba = bg == BgMode::Transparent;
    let tiles: Vec<(&str, Vec<u8>)> = panels
        .par_iter()
        .map(|&(label, view)| {
            let mut scratch = FrameScratch::new(tile_w, tile_h, ssaa, bg);
            rasterize_item_single_view(
                mesh,
                cfg,
                &player_assets,
                view,
                0.0,
                None,
                tile_w,
                tile_h,
                &mut scratch,
            );
            let mut buf = Vec::new();
            if is_rgba {
                scratch.downsample_rgba(&mut buf);
            } else {
                scratch.downsample_rgb(&mut buf);
            }
            (label, buf)
        })
        .collect();

    if is_rgba {
        let (w, h, data) = compose_contact_sheet_rgba(&tiles, tile_w, tile_h, 2, [64, 72, 86, 255]);
        (w, h, data, true)
    } else {
        let border = if bg == BgMode::Light {
            [180, 188, 198]
        } else {
            [48, 56, 70]
        };
        let (w, h, data) = compose_contact_sheet_rgb(&tiles, tile_w, tile_h, 2, border);
        (w, h, data, false)
    }
}

/// Renders a single view (including `gui`, `firstperson`, `thirdperson`, `fp+3p`, `ground`, `fixed`, `head`) of a Java item.
#[allow(clippy::too_many_arguments)]
pub fn render_item_single(
    mesh: &ItemRenderMesh,
    cfg: &ItemRenderConfig<'_>,
    view: ItemView,
    time_s: f64,
    width: u32,
    height: u32,
    ssaa: u32,
    bg: BgMode,
) -> (u32, u32, Vec<u8>, bool) {
    let player_assets = PlayerRenderAssets::from_appearance(&cfg.appearance);
    let is_rgba = bg == BgMode::Transparent;
    if view == ItemView::Fp3p {
        let left_w = width / 2;
        let right_w = width.saturating_sub(left_w);
        let mut left_scratch = FrameScratch::new(left_w.max(1), height, ssaa, bg);
        let mut right_scratch = FrameScratch::new(right_w.max(1), height, ssaa, bg);
        rasterize_item_single_view(
            mesh,
            cfg,
            &player_assets,
            ItemView::FirstPerson,
            time_s,
            None,
            left_w,
            height,
            &mut left_scratch,
        );
        rasterize_item_single_view(
            mesh,
            cfg,
            &player_assets,
            ItemView::ThirdPerson,
            time_s,
            None,
            right_w,
            height,
            &mut right_scratch,
        );
        let mut left_buf = Vec::new();
        let mut right_buf = Vec::new();
        let mut out = Vec::new();
        if is_rgba {
            left_scratch.downsample_rgba(&mut left_buf);
            right_scratch.downsample_rgba(&mut right_buf);
            blit_side_by_side_rgba(&left_buf, left_w, &right_buf, right_w, height, bg, &mut out);
        } else {
            left_scratch.downsample_rgb(&mut left_buf);
            right_scratch.downsample_rgb(&mut right_buf);
            blit_side_by_side_rgb(&left_buf, left_w, &right_buf, right_w, height, bg, &mut out);
        }
        return (width, height, out, is_rgba);
    }

    let mut scratch = FrameScratch::new(width, height, ssaa, bg);
    rasterize_item_single_view(
        mesh,
        cfg,
        &player_assets,
        view,
        time_s,
        None,
        width,
        height,
        &mut scratch,
    );
    let mut buf = Vec::new();
    if is_rgba {
        scratch.downsample_rgba(&mut buf);
    } else {
        scratch.downsample_rgb(&mut buf);
    }
    (width, height, buf, is_rgba)
}

/// Renders a video of a Java item: the clip of its holder, a 360-degree turntable, or both.
#[allow(clippy::too_many_arguments)]
pub fn render_item_video(
    mesh: &ItemRenderMesh,
    cfg: &ItemRenderConfig<'_>,
    view: ItemView,
    turntable: bool,
    duration: Option<f64>,
    width: u32,
    height: u32,
    fps: u32,
    ssaa: u32,
    bg: BgMode,
    out_path: &Path,
) -> Result<BenchMetrics, String> {
    let t0 = Instant::now();
    let duration = match (duration, cfg.player_clip) {
        (Some(secs), _) => secs,
        (None, Some(clip)) => clip.length,
        (None, None) if turntable => 3.0,
        (None, None) => return Err("an item video needs --player-anim or --turntable".into()),
    }
    .max(1.0 / f64::from(fps));
    let total_frames = ((duration * f64::from(fps)).round() as usize).max(1);
    let player_assets = PlayerRenderAssets::from_appearance(&cfg.appearance);
    let base_yaw = match view {
        ItemView::ThirdPerson => 38.0,
        ItemView::Head => 32.0,
        ItemView::Fixed => 180.0,
        ItemView::Custom(y, _) => y,
        _ => -42.0,
    };
    let effective_view = match view {
        ItemView::Sheet | ItemView::Gui => ItemView::Custom(-42.0, 22.0),
        other => other,
    };

    let mut sink = VideoSink::open(out_path, width, height, fps)?;
    let mut start = 0usize;
    while start < total_frames {
        let end = (start + FRAME_CHUNK_SIZE).min(total_frames);
        let chunk: Vec<Vec<u8>> = (start..end)
            .into_par_iter()
            .map_init(
                || FrameScratch::new(width, height, ssaa, bg),
                |scratch, frame_idx| {
                    let frac = (frame_idx as f64) / (total_frames as f64);
                    let time_s = frame_idx as f64 / f64::from(fps);
                    let yaw = turntable.then_some(base_yaw + 360.0 * frac);
                    if effective_view == ItemView::Fp3p {
                        let left_w = width / 2;
                        let right_w = width.saturating_sub(left_w);
                        let mut ls = FrameScratch::new(left_w.max(1), height, ssaa, bg);
                        let mut rs = FrameScratch::new(right_w.max(1), height, ssaa, bg);
                        rasterize_item_single_view(
                            mesh,
                            cfg,
                            &player_assets,
                            ItemView::FirstPerson,
                            time_s,
                            None,
                            left_w,
                            height,
                            &mut ls,
                        );
                        rasterize_item_single_view(
                            mesh,
                            cfg,
                            &player_assets,
                            ItemView::ThirdPerson,
                            time_s,
                            yaw,
                            right_w,
                            height,
                            &mut rs,
                        );
                        let mut lb = Vec::new();
                        let mut rb = Vec::new();
                        let mut out = Vec::new();
                        ls.downsample_rgb(&mut lb);
                        rs.downsample_rgb(&mut rb);
                        blit_side_by_side_rgb(&lb, left_w, &rb, right_w, height, bg, &mut out);
                        out
                    } else {
                        rasterize_item_single_view(
                            mesh,
                            cfg,
                            &player_assets,
                            effective_view,
                            time_s,
                            yaw,
                            width,
                            height,
                            scratch,
                        );
                        let mut rgb = Vec::new();
                        scratch.downsample_rgb(&mut rgb);
                        rgb
                    }
                },
            )
            .collect();
        for frame in &chunk {
            sink.write_frame(frame)?;
        }
        start = end;
    }
    sink.finish()?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(BenchMetrics {
        cube_count: mesh.item.model.elements.len(),
        quad_count: mesh.total_quads,
        width,
        height,
        ssaa,
        fps,
        frames: total_frames,
        total_ms: elapsed_ms,
        ms_per_frame: elapsed_ms / total_frames as f64,
        effective_fps: if elapsed_ms > 0.0 {
            total_frames as f64 / (elapsed_ms / 1000.0)
        } else {
            0.0
        },
        peak_rss_kb: peak_rss_kb(),
    })
}

pub fn peak_rss_kb() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:")
            && let Some(num) = rest.split_whitespace().next()
            && let Ok(val) = num.parse::<u64>()
        {
            return val;
        }
    }
    0
}

#[cfg(test)]
mod texel_span_tests {
    use super::texel_span;

    #[test]
    fn a_face_never_reads_the_neighbouring_texel() {
        let iz = [0.31_f32, 0.007, 1.9];
        let edge = |a: f32, b: f32, c: f32| {
            let uv = [a / 64.0 * iz[0], b / 64.0 * iz[1], c / 64.0 * iz[2]];
            texel_span(&uv, &iz, 64)
        };
        assert_eq!(edge(32.0, 36.0, 36.0), (32, 35));
        assert_eq!(edge(36.0, 32.0, 32.0), (32, 35));
        assert_eq!(edge(0.0, 64.0, 0.0), (0, 63));
        assert_eq!(edge(5.0, 5.0, 5.0), (5, 5));
        assert_eq!(edge(5.25, 5.5, 7.5), (5, 7));
    }
}
