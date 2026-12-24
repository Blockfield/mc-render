//! Minecraft Steve player rig, 64x64 skin textures, TaCZ 1st-person hands, and PlayerAnimator evaluator.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

use rustc_hash::FxHashMap;
use serde_json::Value;

use crate::assets::{Mips, TexImage, Texel, decode_png};
use crate::bedrock::{BedrockModel, BedrockPose, BedrockQuad};
use crate::cloth::{Cloth, Wind};
use crate::math::{Aabb, Affine3x4};

const PIXELS_PER_BLOCK: f64 = 16.0;

/// The game draws players this much smaller than their model.
pub const PLAYER_MODEL_SCALE: f64 = 0.9375;

/// Height of the model origin above the feet, as `LivingEntityRenderer` lifts it.
const MODEL_LIFT: f64 = 1.501;

/// PlayerAnimator rounds every key down to a whole tick.
const TICKS_PER_SECOND: f64 = 20.0;

/// Pixels from the shoulder to the elbow.
const ELBOW: f64 = 5.0;

/// Pixels from the hip to the knee.
const KNEE: f64 = 6.0;

/// Canonical names of the PlayerAnimator parts, the held item included.
pub const PLAYER_PARTS: [&str; 8] = [
    "body",
    "head",
    "torso",
    "rightArm",
    "leftArm",
    "rightLeg",
    "leftLeg",
    "rightItem",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayerEasing {
    Linear,
    Step,
    CatmullRom,
    InSine,
    OutSine,
    InOutSine,
    InQuad,
    OutQuad,
    InOutQuad,
    InCubic,
    OutCubic,
    InOutCubic,
    InQuart,
    OutQuart,
    InOutQuart,
    InExpo,
    OutExpo,
    InOutExpo,
    InBack,
    OutBack,
    InOutBack,
}

impl PlayerEasing {
    fn parse(s: &str) -> Self {
        let normalized: String = s
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match normalized.as_str() {
            "step" | "constant" => Self::Step,
            "catmullrom" => Self::CatmullRom,
            "insine" | "easeinsine" => Self::InSine,
            "outsine" | "easeoutsine" => Self::OutSine,
            "inoutsine" | "easeinoutsine" => Self::InOutSine,
            "inquad" | "easeinquad" => Self::InQuad,
            "outquad" | "easeoutquad" => Self::OutQuad,
            "inoutquad" | "easeinoutquad" => Self::InOutQuad,
            "incubic" | "easeincubic" => Self::InCubic,
            "outcubic" | "easeoutcubic" => Self::OutCubic,
            "inoutcubic" | "easeinoutcubic" => Self::InOutCubic,
            "inquart" | "easeinquart" => Self::InQuart,
            "outquart" | "easeoutquart" => Self::OutQuart,
            "inoutquart" | "easeinoutquart" => Self::InOutQuart,
            "inexpo" | "easeinexpo" => Self::InExpo,
            "outexpo" | "easeoutexpo" => Self::OutExpo,
            "inoutexpo" | "easeinoutexpo" => Self::InOutExpo,
            "inback" | "easeinback" => Self::InBack,
            "outback" | "easeoutback" => Self::OutBack,
            "inoutback" | "easeinoutback" => Self::InOutBack,
            _ => Self::Linear,
        }
    }

    fn apply(self, t: f64) -> f64 {
        let u = t.clamp(0.0, 1.0);
        match self {
            Self::Linear | Self::CatmullRom => u,
            Self::Step => 0.0,
            Self::InSine => 1.0 - ((u * PI) * 0.5).cos(),
            Self::OutSine => ((u * PI) * 0.5).sin(),
            Self::InOutSine => -((PI * u).cos() - 1.0) * 0.5,
            Self::InQuad => u * u,
            Self::OutQuad => 1.0 - (1.0 - u) * (1.0 - u),
            Self::InOutQuad => {
                if u < 0.5 {
                    2.0 * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(2) * 0.5
                }
            }
            Self::InCubic => u * u * u,
            Self::OutCubic => 1.0 - (1.0 - u).powi(3),
            Self::InOutCubic => {
                if u < 0.5 {
                    4.0 * u * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(3) * 0.5
                }
            }
            Self::InQuart => u.powi(4),
            Self::OutQuart => 1.0 - (1.0 - u).powi(4),
            Self::InOutQuart => {
                if u < 0.5 {
                    8.0 * u.powi(4)
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(4) * 0.5
                }
            }
            Self::InExpo => {
                if u <= 0.0 {
                    0.0
                } else {
                    2.0f64.powf(10.0 * u - 10.0)
                }
            }
            Self::OutExpo => {
                if u >= 1.0 {
                    1.0
                } else {
                    1.0 - 2.0f64.powf(-10.0 * u)
                }
            }
            Self::InOutExpo => {
                if u <= 0.0 {
                    0.0
                } else if u >= 1.0 {
                    1.0
                } else if u < 0.5 {
                    2.0f64.powf(20.0 * u - 10.0) * 0.5
                } else {
                    (2.0 - 2.0f64.powf(-20.0 * u + 10.0)) * 0.5
                }
            }
            Self::InBack => {
                let c1 = 1.70158;
                let c3 = c1 + 1.0;
                c3 * u * u * u - c1 * u * u
            }
            Self::OutBack => {
                let c1 = 1.70158;
                let c3 = c1 + 1.0;
                1.0 + c3 * (u - 1.0).powi(3) + c1 * (u - 1.0).powi(2)
            }
            Self::InOutBack => {
                let c1 = 1.70158;
                let c2 = c1 * 1.525;
                if u < 0.5 {
                    ((2.0 * u).powi(2) * ((c2 + 1.0) * 2.0 * u - c2)) * 0.5
                } else {
                    ((2.0 * u - 2.0).powi(2) * ((c2 + 1.0) * (u * 2.0 - 2.0) + c2) + 2.0) * 0.5
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct PlayerKeyframe {
    pub time: f64,
    pub pre: [f64; 3],
    pub post: [f64; 3],
    pub easing: PlayerEasing,
}

#[derive(Debug, Clone, Default)]
pub struct PlayerChannel {
    pub keyframes: Vec<PlayerKeyframe>,
}

impl PlayerChannel {
    /// Samples the player animation channel at `t` seconds.
    pub fn sample(&self, t: f64, default: [f64; 3]) -> [f64; 3] {
        let keys = &self.keyframes;
        if keys.is_empty() {
            return default;
        }
        if keys.len() == 1 || t <= keys[0].time {
            return keys[0].pre;
        }
        let last = keys.len() - 1;
        if t >= keys[last].time {
            return keys[last].post;
        }
        let next_idx = keys.partition_point(|k| k.time <= t);
        let i = next_idx.saturating_sub(1);
        let j = next_idx.min(last);
        if i == j {
            return keys[i].post;
        }
        let k0 = &keys[i];
        let k1 = &keys[j];
        let dt = k1.time - k0.time;
        if dt <= 1e-12 {
            return k0.post;
        }
        let raw_u = ((t - k0.time) / dt).clamp(0.0, 1.0);
        if k0.easing == PlayerEasing::Step {
            return k0.post;
        }
        if k0.easing == PlayerEasing::CatmullRom || k1.easing == PlayerEasing::CatmullRom {
            let p1 = k0.post;
            let p2 = k1.pre;
            let p0 = if i > 0 { keys[i - 1].post } else { p1 };
            let p3 = if j + 1 < keys.len() {
                keys[j + 1].pre
            } else {
                p2
            };
            return catmull_rom(p0, p1, p2, p3, raw_u);
        }
        let u = k0.easing.apply(raw_u);
        [
            k0.post[0] + (k1.pre[0] - k0.post[0]) * u,
            k0.post[1] + (k1.pre[1] - k0.post[1]) * u,
            k0.post[2] + (k1.pre[2] - k0.post[2]) * u,
        ]
    }
}

#[derive(Debug, Clone, Default)]
pub struct PlayerBoneAnim {
    pub position: Option<PlayerChannel>,
    pub rotation: Option<PlayerChannel>,
    pub scale: Option<PlayerChannel>,
    /// Fold of the elbow or knee, from the first axis of the `<part>_bend` rotation.
    pub bend: Option<PlayerChannel>,
}

impl PlayerBoneAnim {
    /// Samples every channel the clip has; the missing ones stay with the layer below.
    pub fn sample(&self, t: f64) -> PlayerBoneSample {
        let at = |channel: &Option<PlayerChannel>| {
            channel.as_ref().map(|c| c.sample(t, [0.0, 0.0, 0.0]))
        };
        PlayerBoneSample {
            pos_px: at(&self.position),
            rot_deg: at(&self.rotation),
            scale: at(&self.scale),
            bend_deg: at(&self.bend).map(|b| b[0]),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PlayerClip {
    pub name: String,
    pub length: f64,
    pub looped: bool,
    pub bones: FxHashMap<String, PlayerBoneAnim>,
}

#[derive(Debug, Clone, Default)]
pub struct PlayerAnimationSet {
    pub clips: BTreeMap<String, PlayerClip>,
}

impl PlayerAnimationSet {
    /// Parses a TaCZ / PlayerAnimator `.player_animation.json` file.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let root: Value = serde_json::from_slice(bytes)
            .map_err(|e| format!("invalid player_animation.json: {e}"))?;
        let anims = root
            .get("animations")
            .and_then(Value::as_object)
            .ok_or_else(|| "player_animation.json missing \"animations\" object".to_owned())?;

        let mut clips = BTreeMap::new();
        for (name, cval) in anims {
            let Some(cobj) = cval.as_object() else {
                continue;
            };
            let explicit_len = cobj.get("animation_length").and_then(as_f64);
            let looped = match cobj.get("loop") {
                Some(Value::Bool(b)) => *b,
                Some(Value::String(s)) => s.eq_ignore_ascii_case("true"),
                _ => false,
            };
            let mut max_key_t = 0.0f64;
            let mut bones: FxHashMap<String, PlayerBoneAnim> = FxHashMap::default();
            if let Some(bones_obj) = cobj.get("bones").and_then(Value::as_object) {
                for (bname, bval) in bones_obj {
                    let Some(bobj) = bval.as_object() else {
                        continue;
                    };
                    let canonical = normalize_player_bone_name(bname);
                    let position = bobj.get("position").and_then(parse_player_channel);
                    let rotation = bobj.get("rotation").and_then(parse_player_channel);
                    let scale = bobj.get("scale").and_then(parse_player_channel);
                    for ch in [&position, &rotation, &scale].into_iter().flatten() {
                        if let Some(last) = ch.keyframes.last() {
                            max_key_t = max_key_t.max(last.time);
                        }
                    }
                    if let Some(limb) = canonical.strip_suffix("Bend") {
                        bones.entry(limb.to_owned()).or_default().bend = rotation;
                        continue;
                    }
                    let bone = bones.entry(canonical).or_default();
                    bone.position = position;
                    bone.rotation = rotation;
                    bone.scale = scale;
                }
            }
            let length = explicit_len
                .map_or(max_key_t, |l| {
                    (l * TICKS_PER_SECOND).ceil() / TICKS_PER_SECOND
                })
                .max(0.0);
            clips.insert(
                name.clone(),
                PlayerClip {
                    name: name.clone(),
                    length,
                    looped,
                    bones,
                },
            );
        }

        Ok(Self { clips })
    }

    /// Selects a clip by name, falling back to `hold_upper` or the first available clip.
    pub fn resolve_clip(&self, preferred: Option<&str>) -> Result<Option<&PlayerClip>, String> {
        if let Some(name) = preferred {
            self.clips.get(name).map(Some).ok_or_else(|| {
                let known: Vec<&str> = self.clips.keys().map(String::as_str).collect();
                format!(
                    "player clip {name:?} not found; the file has: {}",
                    known.join(", ")
                )
            })
        } else if let Some(hold) = self.clips.get("hold_upper") {
            Ok(Some(hold))
        } else {
            Ok(self.clips.values().next())
        }
    }

    /// Returns a complementary lower-body clip (`hold_lower`) when `clip` only animates upper bones.
    pub fn lower_fallback_for(&self, clip: Option<&PlayerClip>) -> Option<&PlayerClip> {
        let active = clip?;
        if active.bones.contains_key("rightLeg") || active.bones.contains_key("leftLeg") {
            return None;
        }
        self.clips.get("hold_lower")
    }
}

/// Humanoid character body part slots matched by vanilla armor and 3D wearables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HumanoidSlot {
    Head = 0,
    Body = 1,
    RightArm = 2,
    LeftArm = 3,
    RightLeg = 4,
    LeftLeg = 5,
}

impl HumanoidSlot {
    /// Matches a Bedrock or GeckoLib bone name (case-insensitive) to a humanoid body slot.
    pub fn from_bone_name(raw: &str) -> Option<Self> {
        let norm: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match norm.as_str() {
            "head" | "armorhead" | "bipedhead" => Some(Self::Head),
            "body" | "torso" | "armorbody" | "bipedbody" => Some(Self::Body),
            "rightarm" | "armorrightarm" | "bipedrightarm" => Some(Self::RightArm),
            "leftarm" | "armorleftarm" | "bipedleftarm" => Some(Self::LeftArm),
            "rightleg" | "armorrightleg" | "bipedrightleg" | "rightboot" | "armorrightboot"
            | "bipedrightboot" => Some(Self::RightLeg),
            "leftleg" | "armorleftleg" | "bipedleftleg" | "leftboot" | "armorleftboot"
            | "bipedleftboot" => Some(Self::LeftLeg),
            _ => None,
        }
    }
}

/// Seated or standing stance for a vehicle passenger rig.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassengerStance {
    Sit,
    Stand,
}

impl PassengerStance {
    /// Parses `sit` or `stand` (case-insensitive).
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "sit" | "sitting" | "seated" => Ok(Self::Sit),
            "stand" | "standing" => Ok(Self::Stand),
            other => Err(format!(
                "invalid passenger stance {other:?}: expected sit or stand"
            )),
        }
    }
}

/// Generic Bedrock/GeckoLib 3D wearable bound to humanoid character bones.
#[derive(Debug, Clone)]
pub struct Wearable {
    pub model: BedrockModel,
    pub texture: Arc<TexImage>,
    pub bind_pose: BedrockPose,
    pub bone_slots: Vec<Option<HumanoidSlot>>,
    pub has_right_arm: bool,
    pub has_left_arm: bool,
    /// Whether the geometry has shins, so that its limbs fold with the clip.
    pub jointed: bool,
    joints: Vec<Option<Joint>>,
    sleeves: Vec<Vec<SleeveQuad>>,
    cloth: Vec<Vec<Cloth>>,
    drawn: Vec<usize>,
}

/// The part of a jointed leg a bone draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Joint {
    Thigh,
    Knee,
    Shin,
}

/// A sleeve face in pixels of the arm, whole on one side of the elbow.
#[derive(Debug, Clone)]
struct SleeveQuad {
    quad: BedrockQuad,
    forearm: bool,
}

const ELBOW_Y: f32 = (ELBOW / PIXELS_PER_BLOCK) as f32;

/// Cuts a cube that stands along the arm at the elbow plane; any other goes to the nearer half.
fn cut_at_elbow(cube: Vec<BedrockQuad>, out: &mut Vec<SleeveQuad>) {
    let same = |a: f32, b: f32| (a - b).abs() < 1e-5;
    let level = |quad: &BedrockQuad| {
        let [a, b, c, d] = quad.verts.map(|v| v[1]);
        same(a, d) && same(b, c)
    };
    if cube.iter().all(level) {
        cube.into_iter()
            .for_each(|quad| cut_level_at_elbow(quad, out));
        return;
    }
    let corners = || cube.iter().flat_map(|quad| quad.verts);
    let middle = corners().map(|v| v[1]).sum::<f32>() / corners().count() as f32;
    let forearm = middle > ELBOW_Y;
    out.extend(cube.into_iter().map(|quad| SleeveQuad { quad, forearm }));
}

fn cut_level_at_elbow(quad: BedrockQuad, out: &mut Vec<SleeveQuad>) {
    let (top, bottom) = (quad.verts[0][1], quad.verts[1][1]);
    if top.max(bottom) <= ELBOW_Y || top.min(bottom) >= ELBOW_Y {
        let forearm = top.max(bottom) > ELBOW_Y;
        out.push(SleeveQuad { quad, forearm });
        return;
    }
    let share = (ELBOW_Y - top) / (bottom - top);
    let (mut first, mut second) = (quad.clone(), quad);
    for (from, to) in [(0, 1), (3, 2)] {
        let (a, b) = (first.verts[from], first.verts[to]);
        let joint = [
            a[0] + (b[0] - a[0]) * share,
            ELBOW_Y,
            a[2] + (b[2] - a[2]) * share,
        ];
        let (ua, ub) = (first.uvs[from], first.uvs[to]);
        let uv = [
            ua[0] + (ub[0] - ua[0]) * share,
            ua[1] + (ub[1] - ua[1]) * share,
        ];
        (first.verts[to], first.uvs[to]) = (joint, uv);
        (second.verts[from], second.uvs[from]) = (joint, uv);
    }
    let starts_on_forearm = top > bottom;
    out.push(SleeveQuad {
        quad: first,
        forearm: starts_on_forearm,
    });
    out.push(SleeveQuad {
        quad: second,
        forearm: !starts_on_forearm,
    });
}

impl Wearable {
    /// Builds a wearable from a parsed Bedrock geometry model and texture, mapping bones and
    /// nested child subtrees onto humanoid slots.
    pub fn new(model: BedrockModel, texture: Arc<TexImage>) -> Self {
        let mut bind_pose = BedrockPose::default();
        model.evaluate_pose(None, 0.0, &mut bind_pose);
        let mut bone_slots = vec![None; model.bones.len()];
        let mut has_right_arm = false;
        let mut has_left_arm = false;
        let mut joints = vec![None; model.bones.len()];

        for (i, bone) in model.bones.iter().enumerate() {
            let slot = HumanoidSlot::from_bone_name(&bone.name)
                .or_else(|| bone.parent.and_then(|p| bone_slots[p]));
            bone_slots[i] = slot;
            let name = bone.name.to_ascii_lowercase();
            joints[i] = match name.as_str() {
                "leftleg" | "rightleg" => Some(Joint::Thigh),
                "leftknee" | "rightknee" => Some(Joint::Knee),
                "leftshin" | "rightshin" => Some(Joint::Shin),
                _ => bone.parent.and_then(|parent| joints[parent]),
            };
            if !bone.quads.is_empty() {
                match slot {
                    Some(HumanoidSlot::RightArm) => has_right_arm = true,
                    Some(HumanoidSlot::LeftArm) => has_left_arm = true,
                    _ => {}
                }
            }
        }

        let locals = parts_from_geometry();
        let jointed = joints.contains(&Some(Joint::Shin));
        let sleeves = model
            .bones
            .iter()
            .enumerate()
            .map(|(i, bone)| {
                let mut cut = Vec::new();
                if let Some(slot @ (HumanoidSlot::RightArm | HumanoidSlot::LeftArm)) = bone_slots[i]
                    && jointed
                {
                    let local = locals[slot as usize].mul(&bind_pose.world_mats[i]);
                    let mut start = 0;
                    for &end in &bone.cube_ends {
                        let cube = bone.quads[start..end].iter();
                        start = end;
                        cut_at_elbow(
                            cube.map(|q| transformed_quad(q, &local)).collect(),
                            &mut cut,
                        );
                    }
                }
                cut
            })
            .collect();
        let cloth = model
            .bones
            .iter()
            .enumerate()
            .map(|(i, bone)| {
                let Some(slot) = bone_slots[i] else {
                    return Vec::new();
                };
                let rest = locals[slot as usize].mul(&bind_pose.world_mats[i]);
                let loose = bone.loose.iter().map(|loose| {
                    let quads: Vec<_> = bone
                        .quads
                        .iter()
                        .filter(|quad| quad.cube == loose.cube)
                        .cloned()
                        .collect();
                    Cloth::new(loose, &quads, bone.pivot, &rest)
                });
                loose.collect()
            })
            .collect();
        Self {
            drawn: (0..model.bones.len()).collect(),
            model,
            texture,
            bind_pose,
            bone_slots,
            has_right_arm,
            has_left_arm,
            jointed,
            joints,
            sleeves,
            cloth,
        }
    }

    /// Loads a Bedrock/GeckoLib wearable geometry JSON and PNG texture from disk.
    pub fn load(geo_path: &Path, tex_path: &Path) -> Result<Self, String> {
        let geo_bytes = std::fs::read(geo_path)
            .map_err(|e| format!("read wearable geo {}: {e}", geo_path.display()))?;
        let model = BedrockModel::parse(&geo_bytes, None)
            .map_err(|e| format!("wearable {}: {e}", geo_path.display()))?;
        let tex_bytes = std::fs::read(tex_path)
            .map_err(|e| format!("read wearable texture {}: {e}", tex_path.display()))?;
        let texture = decode_png(&tex_bytes)
            .map(Arc::new)
            .ok_or_else(|| format!("invalid PNG wearable texture: {}", tex_path.display()))?;
        Ok(Self::new(model, texture))
    }

    /// Names of the bones `posed_quads` returns, in its order.
    pub(crate) fn posed_bones(&self) -> impl Iterator<Item = &str> {
        self.drawn
            .iter()
            .filter(|&&i| {
                self.bone_slots[i].is_some()
                    && !self.model.bones[i].quads.is_empty()
                    && self.bind_pose.visible[i]
            })
            .map(|&i| self.model.bones[i].name.as_str())
    }

    /// Draws in the order of `UniformModel` of the Blockfield client, which decides between faces
    /// of equal depth: limb by limb, a leg from the thigh through the shin to the knee pad, and
    /// the cloth that ends at the knee before the rest of its bone.
    pub fn draw_in_game_order(&mut self) {
        let locals = parts_from_geometry();
        for (i, bone) in self.model.bones.iter_mut().enumerate() {
            let (Some(slot), Some(Joint::Thigh | Joint::Shin)) =
                (self.bone_slots[i], self.joints[i])
            else {
                continue;
            };
            let rest = locals[slot as usize].mul(&self.bind_pose.world_mats[i]);
            let cloth: Vec<u16> = bone
                .quads
                .iter()
                .filter(|quad| transformed_quad(quad, &rest).verts.iter().all(at_knee))
                .map(|quad| quad.cube)
                .collect();
            bone.quads.sort_by_key(|quad| !cloth.contains(&quad.cube));
        }
        self.drawn.sort_by_key(|&i| {
            let joint = match self.joints[i] {
                None | Some(Joint::Thigh) => 0,
                Some(Joint::Shin) => 1,
                Some(Joint::Knee) => 2,
            };
            (self.bone_slots[i].map(|slot| slot as usize), joint)
        });
    }

    /// Every drawn bone in `pose` with its world transform; a jointed wearable folds its limbs, and
    /// in the wind its loose cubes come after the rest of their bone.
    pub fn posed_quads(&self, pose: &PlayerPose) -> Vec<(Cow<'_, [BedrockQuad]>, Affine3x4)> {
        let slots = pose.slots();
        let locals = parts_from_geometry();
        let mut posed = Vec::with_capacity(self.model.bones.len());
        for &i in &self.drawn {
            let bone = &self.model.bones[i];
            let Some(slot) = self.bone_slots[i] else {
                continue;
            };
            if bone.quads.is_empty() || !self.bind_pose.visible[i] {
                continue;
            }
            let part = slots[slot as usize];
            let bend = if self.jointed {
                pose.bends.of(slot)
            } else {
                0.0
            };
            let (upper, lower) = limb_halves(slot, bend);
            let half = part.mul(&match self.joints[i] {
                Some(Joint::Shin) => lower,
                Some(Joint::Knee) => upper.mul(&knee_turn(bend)),
                _ => upper,
            });
            let rest = locals[slot as usize].mul(&self.bind_pose.world_mats[i]);
            let wind = pose.wind.filter(|_| !self.cloth[i].is_empty());
            let folded = if bend == 0.0 {
                None
            } else if !self.sleeves[i].is_empty() {
                Some(bent_sleeve(&self.sleeves[i], bend))
            } else if let Some(joint @ (Joint::Thigh | Joint::Shin)) = self.joints[i] {
                Some(bent_leg(&moved_quads(&bone.quads, &rest), joint, bend))
            } else {
                None
            };
            let Some(wind) = wind else {
                posed.push(match folded {
                    Some(quads) => (Cow::Owned(quads), half),
                    None => (Cow::Borrowed(bone.quads.as_slice()), half.mul(&rest)),
                });
                continue;
            };
            let mut quads = folded.unwrap_or_else(|| moved_quads(&bone.quads, &rest));
            quads.retain(|quad| bone.loose.iter().all(|loose| loose.cube != quad.cube));
            let pull = wind.inside(&half);
            let elbow = elbow_turn(bend);
            let arm = matches!(slot, HumanoidSlot::RightArm | HumanoidSlot::LeftArm);
            for cloth in &self.cloth[i] {
                let forearm = arm && bend != 0.0 && cloth.seam_height() >= f64::from(ELBOW_Y);
                quads.extend(cloth.hang(&pull, forearm.then_some(&elbow)));
            }
            posed.push((Cow::Owned(quads), half));
        }
        posed
    }

    /// Computes the world-space AABB of all matched wearable bones in `pose`.
    pub fn bounds(&self, pose: &PlayerPose) -> Option<Aabb> {
        posed_corners(&self.posed_quads(pose))
            .map(|[x, y, z]| Aabb::new(x, y, z, x, y, z))
            .reduce(Aabb::union)
    }
}

/// World positions of every corner of `posed` quads.
pub fn posed_corners<'a>(
    posed: &'a [(Cow<'_, [BedrockQuad]>, Affine3x4)],
) -> impl Iterator<Item = [f64; 3]> + 'a {
    posed.iter().flat_map(|(quads, world)| {
        quads.iter().flat_map(|quad| quad.verts).map(|v| {
            let (x, y, z) = world.apply_point(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            [x, y, z]
        })
    })
}

fn moved_quads(quads: &[BedrockQuad], by: &Affine3x4) -> Vec<BedrockQuad> {
    quads
        .iter()
        .map(|quad| transformed_quad(quad, by))
        .collect()
}

fn transformed_quad(quad: &BedrockQuad, by: &Affine3x4) -> BedrockQuad {
    let (nx, ny, nz) = by.apply_dir(
        f64::from(quad.normal[0]),
        f64::from(quad.normal[1]),
        f64::from(quad.normal[2]),
    );
    BedrockQuad {
        verts: quad.verts.map(|v| {
            let (x, y, z) = by.apply_point(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            [x as f32, y as f32, z as f32]
        }),
        normal: [nx as f32, ny as f32, nz as f32],
        ..quad.clone()
    }
}

/// Turns the forearm around the elbow.
fn elbow_turn(bend: f64) -> Affine3x4 {
    Affine3x4::translation(0.0, ELBOW / PIXELS_PER_BLOCK, 0.0)
        .mul(&Affine3x4::from_axis_angle(1.0, 0.0, 0.0, bend))
        .mul(&Affine3x4::translation(0.0, -ELBOW / PIXELS_PER_BLOCK, 0.0))
}

/// Turns the forearm and slants the ring between both halves of the sleeve.
fn bent_sleeve(sleeve: &[SleeveQuad], bend: f64) -> Vec<BedrockQuad> {
    let elbow = elbow_turn(bend);
    let slope = (bend / 2.0).tan() as f32;
    sleeve
        .iter()
        .map(|face| {
            let mut out = if face.forearm {
                transformed_quad(&face.quad, &elbow)
            } else {
                face.quad.clone()
            };
            for (vert, rest) in out.verts.iter_mut().zip(&face.quad.verts) {
                if (rest[1] - ELBOW_Y).abs() < 1e-5 {
                    *vert = [rest[0], rest[1] - rest[2] * slope, rest[2]];
                }
            }
            out
        })
        .collect()
}

const KNEE_Y: f32 = (KNEE / PIXELS_PER_BLOCK) as f32;

/// Half the depth of a trouser leg in pixels.
const LEG_HALF: f64 = 2.185;

fn at_knee(vertex: &[f32; 3]) -> bool {
    (vertex[1] - KNEE_Y).abs() < 1e-4
}

/// Farthest the outer edge of a trouser half runs past the knee, in halves of its depth; a sharper
/// bend shows a flat between both edges instead of a spike.
const KNEE_RUN: f64 = 0.6;

/// Pixels the knee pad sinks into the cloth of a leg folded all the way.
const KNEE_SINK: f64 = 0.6;

/// Pixels the edge `z` of a trouser half runs past the knee.
fn knee_run(z: f64, bend: f64) -> f64 {
    let outward = -z * bend.signum();
    let slope = (bend.abs() / 2.0).tan();
    outward
        * if outward > 0.0 {
            slope.min(KNEE_RUN)
        } else {
            slope
        }
}

/// Turns the knee pad half way and keeps it on the outer side of the bent trouser leg.
fn knee_turn(bend: f64) -> Affine3x4 {
    let half = bend / 2.0;
    let run = knee_run(-LEG_HALF, bend).max(0.0);
    let out = LEG_HALF * (half.cos() - 1.0) + (run - KNEE_SINK) * half.sin().max(0.0);
    Affine3x4::translation(0.0, KNEE / PIXELS_PER_BLOCK, 0.0)
        .mul(&Affine3x4::from_axis_angle(1.0, 0.0, 0.0, half))
        .mul(&Affine3x4::translation(
            0.0,
            -KNEE / PIXELS_PER_BLOCK,
            -out / PIXELS_PER_BLOCK,
        ))
}

/// One half of a trouser leg in its own frame: its open end slants to meet the other half, and the
/// thigh also draws the flat between their outer edges.
fn bent_leg(quads: &[BedrockQuad], joint: Joint, bend: f64) -> Vec<BedrockQuad> {
    let side = if joint == Joint::Thigh { 1.0 } else { -1.0 };
    let slanted = |v: [f32; 3], side: f64| {
        let run = knee_run(f64::from(v[2]), bend) * side;
        [v[0], v[1] + run as f32, v[2]]
    };
    let across = Affine3x4::translation(0.0, KNEE / PIXELS_PER_BLOCK, 0.0)
        .mul(&Affine3x4::from_axis_angle(1.0, 0.0, 0.0, bend))
        .mul(&Affine3x4::translation(0.0, -KNEE / PIXELS_PER_BLOCK, 0.0));
    let half_way = Affine3x4::from_axis_angle(1.0, 0.0, 0.0, bend / 2.0);
    let mut out = Vec::with_capacity(quads.len() + 4);
    for quad in quads {
        let ring: Vec<usize> = (0..4).filter(|&i| at_knee(&quad.verts[i])).collect();
        if ring.len() == 4 {
            continue;
        }
        let mut bent = quad.clone();
        for &i in &ring {
            bent.verts[i] = slanted(quad.verts[i], side);
        }
        if joint == Joint::Thigh && ring.len() == 2 {
            let mut flat = quad.clone();
            for &i in &ring {
                let partner = [i ^ 1, 3 - i]
                    .into_iter()
                    .find(|j| !ring.contains(j))
                    .unwrap_or(i);
                let near = bent.verts[i];
                let (x, y, z) = {
                    let v = slanted(quad.verts[i], -1.0);
                    across.apply_point(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
                };
                let far = [x as f32, y as f32, z as f32];
                let gap = (far[1] - near[1]).hypot(far[2] - near[2]);
                let length = (quad.verts[partner][1] - quad.verts[i][1]).abs();
                let share = (gap / length).min(1.0);
                let (from, to) = (quad.uvs[i], quad.uvs[partner]);
                flat.verts[i] = far;
                flat.uvs[i] = [
                    from[0] + (to[0] - from[0]) * share,
                    from[1] + (to[1] - from[1]) * share,
                ];
                flat.verts[partner] = near;
                flat.uvs[partner] = from;
            }
            let n = quad.normal;
            let (x, y, z) = half_way.apply_dir(f64::from(n[0]), f64::from(n[1]), f64::from(n[2]));
            flat.normal = [x as f32, y as f32, z as f32];
            out.push(flat);
        }
        out.push(bent);
    }
    out
}

/// Converts Bedrock rest-pose humanoid world coordinates into TaCZ 1st-person ModelPart arm space.
pub fn fp_from_humanoid_world() -> Affine3x4 {
    Affine3x4::translation(0.0, 1.5, 0.0).mul(&Affine3x4::scale(-1.0, -1.0, 1.0))
}

#[derive(Debug, Clone, Copy)]
pub struct PlayerPose {
    pub head: Affine3x4,
    pub torso: Affine3x4,
    pub right_arm: Affine3x4,
    pub left_arm: Affine3x4,
    pub right_leg: Affine3x4,
    pub left_leg: Affine3x4,
    pub right_hand_item_mount: Affine3x4,
    pub bends: LimbBends,
    /// What pulls the loose parts of the clothes; without it they stay as they are sewn.
    pub wind: Option<Wind>,
}

/// Folds of the elbows and knees in radians; a clip turns a limb along the line between its ends.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LimbBends {
    pub right_arm: f64,
    pub left_arm: f64,
    pub right_leg: f64,
    pub left_leg: f64,
}

impl LimbBends {
    /// Whether every limb is drawn in one piece.
    pub fn straight(&self) -> bool {
        *self == Self::default()
    }

    fn of(&self, slot: HumanoidSlot) -> f64 {
        match slot {
            HumanoidSlot::RightArm => self.right_arm,
            HumanoidSlot::LeftArm => self.left_arm,
            HumanoidSlot::RightLeg => self.right_leg,
            HumanoidSlot::LeftLeg => self.left_leg,
            HumanoidSlot::Head | HumanoidSlot::Body => 0.0,
        }
    }
}

/// The folded halves of one limb, applied after its own transform in pixels of the model part.
fn limb_halves(slot: HumanoidSlot, bend: f64) -> (Affine3x4, Affine3x4) {
    let (joint, slide) = match slot {
        HumanoidSlot::RightArm | HumanoidSlot::LeftArm => {
            (ELBOW, 2.0 * ELBOW * (1.0 - (bend / 2.0).cos()))
        }
        _ => (KNEE, 0.0),
    };
    let about_x = |angle: f64| Affine3x4::from_axis_angle(1.0, 0.0, 0.0, angle);
    let upper =
        Affine3x4::translation(0.0, slide / PIXELS_PER_BLOCK, 0.0).mul(&about_x(-bend / 2.0));
    let lower = upper
        .mul(&Affine3x4::translation(0.0, joint / PIXELS_PER_BLOCK, 0.0))
        .mul(&about_x(bend))
        .mul(&Affine3x4::translation(0.0, -joint / PIXELS_PER_BLOCK, 0.0));
    (upper, lower)
}

impl Default for PlayerPose {
    fn default() -> Self {
        evaluate_player_pose(None, None, 0.0)
    }
}

impl PlayerPose {
    /// Returns the world transform of every slot's model part.
    pub fn slots(&self) -> [Affine3x4; 6] {
        [
            self.head,
            self.torso,
            self.right_arm,
            self.left_arm,
            self.right_leg,
            self.left_leg,
        ]
    }

    /// Returns world-space delta transforms mapping rest humanoid coordinates onto each posed slot.
    pub fn slot_deltas(&self) -> [Affine3x4; 6] {
        let mut deltas = self.slots();
        for (delta, local) in deltas.iter_mut().zip(parts_from_geometry()) {
            *delta = delta.mul(&local);
        }
        deltas
    }
}

/// Pivots of the standing model parts in pixels, in the order of [`HumanoidSlot`].
const REST_PIVOTS: [[f64; 3]; 6] = [
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [-5.0, 2.0, 0.0],
    [5.0, 2.0, 0.0],
    [-1.9, 12.0, 0.0],
    [1.9, 12.0, 0.0],
];

/// Maps rest humanoid coordinates (y up, one block is 16 pixels) into each slot's model part.
fn parts_from_geometry() -> [Affine3x4; 6] {
    let model = Affine3x4::translation(0.0, 1.5, 0.0).mul(&Affine3x4::scale(-1.0, -1.0, 1.0));
    REST_PIVOTS.map(|[x, y, z]| {
        Affine3x4::translation(
            -x / PIXELS_PER_BLOCK,
            -y / PIXELS_PER_BLOCK,
            -z / PIXELS_PER_BLOCK,
        )
        .mul(&model)
    })
}

/// Maps model parts (y down) into the world of a player whose feet stand at the origin.
fn world_from_model() -> Affine3x4 {
    Affine3x4::scale(-PLAYER_MODEL_SCALE, -PLAYER_MODEL_SCALE, PLAYER_MODEL_SCALE)
        .mul(&Affine3x4::translation(0.0, -MODEL_LIFT, 0.0))
}

/// Evaluates a seated or standing vehicle passenger pose, optionally driven by a PlayerAnimator clip.
pub fn evaluate_passenger_pose(
    stance: PassengerStance,
    primary: Option<&PlayerClip>,
    lower_fallback: Option<&PlayerClip>,
    time_s: f64,
) -> PlayerPose {
    if primary.is_some() {
        let base = evaluate_player_pose(primary, lower_fallback, time_s);
        if stance == PassengerStance::Sit {
            let offset = Affine3x4::translation(0.0, -10.0 / PIXELS_PER_BLOCK, 0.0);
            return PlayerPose {
                head: offset.mul(&base.head),
                torso: offset.mul(&base.torso),
                right_arm: offset.mul(&base.right_arm),
                left_arm: offset.mul(&base.left_arm),
                right_leg: offset.mul(&base.right_leg),
                left_leg: offset.mul(&base.left_leg),
                right_hand_item_mount: offset.mul(&base.right_hand_item_mount),
                bends: base.bends,
                wind: base.wind,
            };
        }
        return base;
    }

    let world_from_mp = world_from_model();
    let (body_offset, r_arm_rot, l_arm_rot, r_leg_rot, l_leg_rot) = match stance {
        PassengerStance::Sit => (
            Affine3x4::translation(0.0, -10.0 / PIXELS_PER_BLOCK, 0.0),
            [-40.0, 0.0, 0.0],
            [-40.0, 0.0, 0.0],
            [-85.0, 12.0, 0.0],
            [-85.0, -12.0, 0.0],
        ),
        PassengerStance::Stand => (
            Affine3x4::IDENTITY,
            [-24.0, 0.0, 0.0],
            [-24.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ),
    };
    let root_mp = body_offset.mul(&world_from_mp);

    let head_mp = static_part_mp([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let torso_mp = static_part_mp([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let right_arm_mp = static_part_mp([-5.0, 2.0, 0.0], r_arm_rot);
    let left_arm_mp = static_part_mp([5.0, 2.0, 0.0], l_arm_rot);
    let right_leg_mp = static_part_mp([-1.9, 12.0, 0.0], r_leg_rot);
    let left_leg_mp = static_part_mp([1.9, 12.0, 0.0], l_leg_rot);

    let right_arm = root_mp.mul(&right_arm_mp);
    let right_hand_item_mount = right_arm.mul(&right_hand_item_offset());

    PlayerPose {
        head: root_mp.mul(&head_mp),
        torso: root_mp.mul(&torso_mp),
        right_arm,
        left_arm: root_mp.mul(&left_arm_mp),
        right_leg: root_mp.mul(&right_leg_mp),
        left_leg: root_mp.mul(&left_leg_mp),
        right_hand_item_mount,
        bends: LimbBends::default(),
        wind: None,
    }
}

/// Evaluates a 3rd-person pose for holding an item, raising the right arm slightly when un-animated.
pub fn evaluate_item_holding_pose(
    primary: Option<&PlayerClip>,
    lower_fallback: Option<&PlayerClip>,
    time_s: f64,
) -> PlayerPose {
    if primary.is_some() {
        return evaluate_player_pose(primary, lower_fallback, time_s);
    }
    let world_from_mp = world_from_model();
    let head_mp = static_part_mp([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let torso_mp = static_part_mp([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let right_arm_mp = static_part_mp([-5.0, 2.0, 0.0], [-22.0, 0.0, 0.0]);
    let left_arm_mp = static_part_mp([5.0, 2.0, 0.0], [0.0, 0.0, 0.0]);
    let right_leg_mp = static_part_mp([-1.9, 12.0, 0.0], [0.0, 0.0, 0.0]);
    let left_leg_mp = static_part_mp([1.9, 12.0, 0.0], [0.0, 0.0, 0.0]);

    let right_arm = world_from_mp.mul(&right_arm_mp);
    let right_hand_item_mount = right_arm.mul(&right_hand_item_offset());

    PlayerPose {
        head: world_from_mp.mul(&head_mp),
        torso: world_from_mp.mul(&torso_mp),
        right_arm,
        left_arm: world_from_mp.mul(&left_arm_mp),
        right_leg: world_from_mp.mul(&right_leg_mp),
        left_leg: world_from_mp.mul(&left_leg_mp),
        right_hand_item_mount,
        bends: LimbBends::default(),
        wind: None,
    }
}

fn static_part_mp(pivot_px: [f64; 3], rot_deg: [f64; 3]) -> Affine3x4 {
    let px = pivot_px[0] / PIXELS_PER_BLOCK;
    let py = pivot_px[1] / PIXELS_PER_BLOCK;
    let pz = pivot_px[2] / PIXELS_PER_BLOCK;
    let rx = Affine3x4::from_axis_angle(1.0, 0.0, 0.0, rot_deg[0].to_radians());
    let ry = Affine3x4::from_axis_angle(0.0, 1.0, 0.0, rot_deg[1].to_radians());
    let rz = Affine3x4::from_axis_angle(0.0, 0.0, 1.0, rot_deg[2].to_radians());
    Affine3x4::translation(px, py, pz)
        .mul(&rz)
        .mul(&ry)
        .mul(&rx)
}

fn right_hand_item_offset() -> Affine3x4 {
    Affine3x4::from_axis_angle(1.0, 0.0, 0.0, (-90.0f64).to_radians())
        .mul(&Affine3x4::from_axis_angle(
            0.0,
            1.0,
            0.0,
            180.0f64.to_radians(),
        ))
        .mul(&Affine3x4::translation(
            1.0 / PIXELS_PER_BLOCK,
            2.0 / PIXELS_PER_BLOCK,
            -10.0 / PIXELS_PER_BLOCK,
        ))
}

/// Vanilla Minecraft base posture applied beneath PlayerAnimator layers in 3rd-person view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VanillaStance {
    #[default]
    Standing,
    Crouching,
    Prone,
    Riding,
}

impl VanillaStance {
    /// Parses a stance name (`stand`, `crouch`, `lie`/`prone`, `ride`).
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "stand" | "standing" | "normal" => Ok(Self::Standing),
            "crouch" | "crouching" | "sneak" | "sneaking" => Ok(Self::Crouching),
            "lie" | "lying" | "prone" | "crawl" | "crawling" | "swim" | "swimming" => {
                Ok(Self::Prone)
            }
            "ride" | "riding" | "sit" | "sitting" | "minecart" => Ok(Self::Riding),
            other => Err(format!(
                "invalid stance {other:?}: expected stand, crouch, lie, or ride"
            )),
        }
    }

    /// Infers the matching vanilla Minecraft base posture from a TaCZ PlayerAnimator clip name.
    pub fn infer_from_clip_name(name: &str) -> Self {
        let lower = name.trim().to_ascii_lowercase();
        if lower == "lie" || lower.starts_with("lie_") {
            Self::Prone
        } else if lower.starts_with("ride") {
            Self::Riding
        } else if lower.starts_with("crouch") {
            Self::Crouching
        } else {
            Self::Standing
        }
    }
}

/// What the animation layers say about one PlayerAnimator part; an absent channel is left to the
/// layer below and, under all of them, to the vanilla pose.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerBoneSample {
    pub pos_px: Option<[f64; 3]>,
    pub rot_deg: Option<[f64; 3]>,
    pub scale: Option<[f64; 3]>,
    pub bend_deg: Option<f64>,
}

impl PlayerBoneSample {
    /// This sample with the channels it lacks taken from the layer below.
    pub fn over(&self, below: &Self) -> Self {
        Self {
            pos_px: self.pos_px.or(below.pos_px),
            rot_deg: self.rot_deg.or(below.rot_deg),
            scale: self.scale.or(below.scale),
            bend_deg: self.bend_deg.or(below.bend_deg),
        }
    }
}

/// Samples of all PlayerAnimator parts, in the order of [`PLAYER_PARTS`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerAnimFrame {
    pub parts: [PlayerBoneSample; PLAYER_PARTS.len()],
}

impl PlayerAnimFrame {
    /// Samples `clip` at `time_s`.
    pub fn of(clip: &PlayerClip, time_s: f64) -> Self {
        let t = sample_player_clip_time(clip, time_s);
        Self {
            parts: PLAYER_PARTS.map(|part| {
                clip.bones
                    .get(part)
                    .map_or_else(PlayerBoneSample::default, |anim| anim.sample(t))
            }),
        }
    }

    /// Lays this frame over the frame of a lower layer.
    pub fn over(&self, below: &Self) -> Self {
        let mut out = *self;
        for (part, under) in out.parts.iter_mut().zip(&below.parts) {
            *part = part.over(under);
        }
        out
    }
}

/// Evaluates world-space transforms for all 6 Minecraft Steve limbs and the TaCZ right-hand weapon mount.
pub fn evaluate_player_pose(
    primary: Option<&PlayerClip>,
    lower_fallback: Option<&PlayerClip>,
    time_s: f64,
) -> PlayerPose {
    let stance = primary
        .or(lower_fallback)
        .map_or(VanillaStance::Standing, |c| {
            VanillaStance::infer_from_clip_name(&c.name)
        });
    evaluate_player_pose_with_stance(stance, primary, lower_fallback, time_s)
}

/// Evaluates world-space Steve limb transforms for `primary` + `lower_fallback` on top of a vanilla Minecraft stance.
pub fn evaluate_player_pose_with_stance(
    stance: VanillaStance,
    primary: Option<&PlayerClip>,
    lower_fallback: Option<&PlayerClip>,
    time_s: f64,
) -> PlayerPose {
    let sampled = |clip: Option<&PlayerClip>| {
        clip.map(|c| PlayerAnimFrame::of(c, time_s))
            .unwrap_or_default()
    };
    let frame = sampled(primary).over(&sampled(lower_fallback));
    evaluate_player_pose_from_frame(stance, &frame)
}

/// Evaluates world-space Steve limb transforms from a pre-blended `PlayerAnimFrame` on top of a vanilla stance.
pub fn evaluate_player_pose_from_frame(
    stance: VanillaStance,
    frame: &PlayerAnimFrame,
) -> PlayerPose {
    let [
        body,
        head,
        torso,
        right_arm,
        left_arm,
        right_leg,
        left_leg,
        item,
    ] = &frame.parts;
    let vanilla = vanilla_stance_parts(stance);
    let samples = [head, torso, right_arm, left_arm, right_leg, left_leg];
    let parts = std::array::from_fn(|i| {
        let (pivot, turn) = vanilla[i];
        let sample = samples[i];
        PosedPart {
            pivot_px: sample.pos_px.map_or(pivot, |[x, y, z]| {
                let [px, py, pz] = REST_PIVOTS[i];
                [px + x, py - y, pz + z]
            }),
            turn: sample.rot_deg.unwrap_or(turn).map(f64::to_radians),
            scale: sample.scale.unwrap_or([1.0; 3]),
            bend: sample.bend_deg.unwrap_or(0.0).to_radians(),
        }
    });
    pose_from_parts(
        &vanilla_stance_root(stance).mul(&eval_body_root_sample(body)),
        &parts,
        &PosedPart {
            pivot_px: item.pos_px.map_or([0.0; 3], |[x, y, z]| [x, -y, z]),
            turn: item.rot_deg.unwrap_or([0.0; 3]).map(f64::to_radians),
            scale: item.scale.unwrap_or([1.0; 3]),
            bend: 0.0,
        },
        false,
    )
}

/// One model part as the game poses it: pivot in pixels (y down), `Rz·Ry·Rx` turn in radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PosedPart {
    pub pivot_px: [f64; 3],
    pub turn: [f64; 3],
    pub scale: [f64; 3],
    pub bend: f64,
}

impl PosedPart {
    pub(crate) fn matrix(&self) -> Affine3x4 {
        let [x, y, z] = self.pivot_px.map(|v| v / PIXELS_PER_BLOCK);
        let [rx, ry, rz] = self.turn;
        Affine3x4::translation(x, y, z)
            .mul(&Affine3x4::from_axis_angle(0.0, 0.0, 1.0, rz))
            .mul(&Affine3x4::from_axis_angle(0.0, 1.0, 0.0, ry))
            .mul(&Affine3x4::from_axis_angle(1.0, 0.0, 0.0, rx))
            .mul(&Affine3x4::scale(
                self.scale[0],
                self.scale[1],
                self.scale[2],
            ))
    }
}

/// The arm as the game hands things to it: `closer` pixels to the side of where it is drawn.
pub(crate) fn hand_matrix(root: &Affine3x4, arm: &PosedPart, closer: f64) -> Affine3x4 {
    let mut hand = *arm;
    hand.pivot_px[0] += closer;
    root.mul(&world_from_model()).mul(&hand.matrix())
}

/// Places six model parts, in the order of [`HumanoidSlot`], and the held item under `root`.
///
/// The hand of `slim` arms is half a pixel closer to the body, and so is the item.
pub fn pose_from_parts(
    root: &Affine3x4,
    parts: &[PosedPart; 6],
    item: &PosedPart,
    slim: bool,
) -> PlayerPose {
    let model = root.mul(&world_from_model());
    let [head, torso, right_arm, left_arm, right_leg, left_leg] =
        parts.map(|part| model.mul(&part.matrix()));
    PlayerPose {
        head,
        torso,
        right_arm,
        left_arm,
        right_leg,
        left_leg,
        right_hand_item_mount: hand_matrix(root, &parts[2], if slim { 0.5 } else { 0.0 })
            .mul(&right_hand_item_offset())
            .mul(&item.matrix()),
        bends: LimbBends {
            right_arm: parts[2].bend,
            left_arm: parts[3].bend,
            right_leg: parts[4].bend,
            left_leg: parts[5].bend,
        },
        wind: None,
    }
}

/// Moves a whole player into a vanilla stance.
pub fn vanilla_stance_root(stance: VanillaStance) -> Affine3x4 {
    match stance {
        VanillaStance::Standing => Affine3x4::IDENTITY,
        VanillaStance::Crouching => Affine3x4::translation(0.0, -0.125, 0.0),
        VanillaStance::Prone => Affine3x4::from_axis_angle(1.0, 0.0, 0.0, (-90.0f64).to_radians())
            .mul(&Affine3x4::translation(0.0, -1.0, 0.3)),
        VanillaStance::Riding => Affine3x4::translation(0.0, -0.35, 0.0),
    }
}

/// Pivots in pixels and turns in degrees of the vanilla parts, in the order of [`HumanoidSlot`].
fn vanilla_stance_parts(stance: VanillaStance) -> [([f64; 3], [f64; 3]); 6] {
    const STILL: [f64; 3] = [0.0, 0.0, 0.0];
    match stance {
        VanillaStance::Crouching => [
            ([0.0, 4.2, 0.0], STILL),
            ([0.0, 3.2, 0.0], [28.6479, 0.0, 0.0]),
            ([-5.0, 5.2, 0.0], [22.9183, 0.0, 0.0]),
            ([5.0, 5.2, 0.0], [22.9183, 0.0, 0.0]),
            ([-1.9, 12.2, 4.0], STILL),
            ([1.9, 12.2, 4.0], STILL),
        ],
        VanillaStance::Riding => [
            (REST_PIVOTS[0], STILL),
            (REST_PIVOTS[1], STILL),
            (REST_PIVOTS[2], [-36.0, 0.0, 0.0]),
            (REST_PIVOTS[3], [-36.0, 0.0, 0.0]),
            (REST_PIVOTS[4], [-81.0, 18.0, 4.5]),
            (REST_PIVOTS[5], [-81.0, -18.0, -4.5]),
        ],
        VanillaStance::Standing | VanillaStance::Prone => REST_PIVOTS.map(|pivot| (pivot, STILL)),
    }
}

fn eval_body_root_sample(sample: &PlayerBoneSample) -> Affine3x4 {
    let [x, y, z] = sample.pos_px.unwrap_or([0.0; 3]);
    let [rx, ry, rz] = sample.rot_deg.unwrap_or([0.0; 3]).map(f64::to_radians);
    let scale = sample.scale.unwrap_or([1.0; 3]);
    Affine3x4::scale(scale[0], scale[1], scale[2]).mul(&body_root(
        [
            -x / PIXELS_PER_BLOCK,
            y / PIXELS_PER_BLOCK,
            z / PIXELS_PER_BLOCK,
        ],
        [-rx, -ry, rz],
    ))
}

/// Turns a whole player about the hips and moves them; blocks and radians.
pub fn body_root(moved: [f64; 3], turn: [f64; 3]) -> Affine3x4 {
    Affine3x4::translation(moved[0], moved[1] + 0.7, moved[2])
        .mul(&Affine3x4::from_axis_angle(0.0, 0.0, 1.0, turn[2]))
        .mul(&Affine3x4::from_axis_angle(0.0, 1.0, 0.0, turn[1]))
        .mul(&Affine3x4::from_axis_angle(1.0, 0.0, 0.0, turn[0]))
        .mul(&Affine3x4::translation(0.0, -0.7, 0.0))
}

/// Samples a PlayerAnimator clip timestamp, wrapping when looped and clamping otherwise.
pub fn sample_player_clip_time(clip: &PlayerClip, time_s: f64) -> f64 {
    if clip.length <= 1e-6 {
        0.0
    } else if clip.looped {
        time_s.rem_euclid(clip.length)
    } else {
        time_s.clamp(0.0, clip.length)
    }
}

pub struct PlayerRig {
    pub slim: bool,
    pub include_overlays: bool,
    pub head: Vec<BedrockQuad>,
    pub torso: Vec<BedrockQuad>,
    pub right_arm: Vec<BedrockQuad>,
    pub left_arm: Vec<BedrockQuad>,
    pub right_leg: Vec<BedrockQuad>,
    pub left_leg: Vec<BedrockQuad>,
    pub fp_right_arm: Vec<BedrockQuad>,
    pub fp_left_arm: Vec<BedrockQuad>,
}

impl PlayerRig {
    /// Builds standard Minecraft 6-part classic Steve geometry plus 1st-person TaCZ arm geometry.
    pub fn new(include_overlays: bool) -> Self {
        Self::with_options(false, include_overlays)
    }

    /// Builds classic (4px arms) or slim (3px Alex arms) Minecraft player geometry with optional
    /// 2nd-layer skin overlays.
    pub fn with_options(slim: bool, include_overlays: bool) -> Self {
        let arm_w = if slim { 3.0 } else { 4.0 };
        let r_arm_x = if slim { -2.0 } else { -3.0 };
        let fp_r_arm_x = if slim { -7.0 } else { -8.0 };
        let fp_arm_y = if slim { 0.5 } else { 0.0 };

        let mut head = build_mp_box([-4.0, -8.0, -4.0], [8.0, 8.0, 8.0], 0.0, 0, 0);
        let mut torso = build_mp_box([-4.0, 0.0, -2.0], [8.0, 12.0, 4.0], 0.0, 16, 16);
        let mut right_arm = build_mp_box([r_arm_x, -2.0, -2.0], [arm_w, 12.0, 4.0], 0.0, 40, 16);
        let mut left_arm = build_mp_box([-1.0, -2.0, -2.0], [arm_w, 12.0, 4.0], 0.0, 32, 48);
        let mut right_leg = build_mp_box([-2.0, 0.0, -2.0], [4.0, 12.0, 4.0], 0.0, 0, 16);
        let mut left_leg = build_mp_box([-2.0, 0.0, -2.0], [4.0, 12.0, 4.0], 0.0, 16, 48);

        let mut fp_right_arm = build_mp_box(
            [fp_r_arm_x, fp_arm_y, -2.0],
            [arm_w, 12.0, 4.0],
            0.0,
            40,
            16,
        );
        let mut fp_left_arm = build_mp_box([4.0, fp_arm_y, -2.0], [arm_w, 12.0, 4.0], 0.0, 32, 48);

        if include_overlays {
            head.extend(build_mp_box(
                [-4.0, -8.0, -4.0],
                [8.0, 8.0, 8.0],
                0.5,
                32,
                0,
            ));
            torso.extend(build_mp_box(
                [-4.0, 0.0, -2.0],
                [8.0, 12.0, 4.0],
                0.25,
                16,
                32,
            ));
            right_arm.extend(build_mp_box(
                [r_arm_x, -2.0, -2.0],
                [arm_w, 12.0, 4.0],
                0.25,
                40,
                32,
            ));
            left_arm.extend(build_mp_box(
                [-1.0, -2.0, -2.0],
                [arm_w, 12.0, 4.0],
                0.25,
                48,
                48,
            ));
            right_leg.extend(build_mp_box(
                [-2.0, 0.0, -2.0],
                [4.0, 12.0, 4.0],
                0.25,
                0,
                32,
            ));
            left_leg.extend(build_mp_box(
                [-2.0, 0.0, -2.0],
                [4.0, 12.0, 4.0],
                0.25,
                0,
                48,
            ));
            fp_right_arm.extend(build_mp_box(
                [fp_r_arm_x, fp_arm_y, -2.0],
                [arm_w, 12.0, 4.0],
                0.25,
                40,
                32,
            ));
            fp_left_arm.extend(build_mp_box(
                [4.0, fp_arm_y, -2.0],
                [arm_w, 12.0, 4.0],
                0.25,
                48,
                48,
            ));
        }

        Self {
            slim,
            include_overlays,
            head,
            torso,
            right_arm,
            left_arm,
            right_leg,
            left_leg,
            fp_right_arm,
            fp_left_arm,
        }
    }

    /// Iterates over all 6 posed 3rd-person body parts with their world transforms.
    pub fn posed_parts<'a>(&'a self, pose: &PlayerPose) -> [(&'a [BedrockQuad], Affine3x4); 6] {
        [
            (&self.head, pose.head),
            (&self.torso, pose.torso),
            (&self.right_arm, pose.right_arm),
            (&self.left_arm, pose.left_arm),
            (&self.right_leg, pose.right_leg),
            (&self.left_leg, pose.left_leg),
        ]
    }

    /// Computes the world-space AABB of the posed 3rd-person Steve rig.
    pub fn bounds(&self, pose: &PlayerPose) -> Aabb {
        let mut acc: Option<Aabb> = None;
        for (quads, mat) in self.posed_parts(pose) {
            for q in quads {
                for v in &q.verts {
                    let (x, y, z) =
                        mat.apply_point(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
                    let b = Aabb::new(x, y, z, x, y, z);
                    acc = Some(acc.map_or(b, |cur| cur.union(b)));
                }
            }
        }
        acc.unwrap_or(Aabb::new(-0.5, 0.0, -0.5, 0.5, 2.0, 0.5))
    }
}

/// Vanilla 2-layer humanoid armor geometry in 64x32 UV space.
pub struct ArmorRig {
    pub layer1_head: Vec<BedrockQuad>,
    pub layer1_torso: Vec<BedrockQuad>,
    pub layer1_right_arm: Vec<BedrockQuad>,
    pub layer1_left_arm: Vec<BedrockQuad>,
    pub layer1_right_leg: Vec<BedrockQuad>,
    pub layer1_left_leg: Vec<BedrockQuad>,
    pub layer1_fp_right_arm: Vec<BedrockQuad>,
    pub layer1_fp_left_arm: Vec<BedrockQuad>,
    pub layer2_torso: Vec<BedrockQuad>,
    pub layer2_right_leg: Vec<BedrockQuad>,
    pub layer2_left_leg: Vec<BedrockQuad>,
}

impl ArmorRig {
    /// Builds standard Minecraft layer_1 (helmet, chestplate, sleeves, boots) and layer_2
    /// (leggings) armor meshes.
    pub fn new() -> Self {
        let mut layer1_head = build_mp_box_uv(
            [-4.0, -8.0, -4.0],
            [8.0, 8.0, 8.0],
            1.0,
            0,
            0,
            64.0,
            32.0,
            false,
        );
        layer1_head.extend(build_mp_box_uv(
            [-4.0, -8.0, -4.0],
            [8.0, 8.0, 8.0],
            1.5,
            32,
            0,
            64.0,
            32.0,
            false,
        ));
        let layer1_torso = build_mp_box_uv(
            [-4.0, 0.0, -2.0],
            [8.0, 12.0, 4.0],
            1.0,
            16,
            16,
            64.0,
            32.0,
            false,
        );
        let layer1_right_arm = build_mp_box_uv(
            [-3.0, -2.0, -2.0],
            [4.0, 12.0, 4.0],
            1.0,
            40,
            16,
            64.0,
            32.0,
            false,
        );
        let layer1_left_arm = build_mp_box_uv(
            [-1.0, -2.0, -2.0],
            [4.0, 12.0, 4.0],
            1.0,
            40,
            16,
            64.0,
            32.0,
            true,
        );
        let layer1_right_leg = build_mp_box_uv(
            [-2.0, 0.0, -2.0],
            [4.0, 12.0, 4.0],
            1.0,
            0,
            16,
            64.0,
            32.0,
            false,
        );
        let layer1_left_leg = build_mp_box_uv(
            [-2.0, 0.0, -2.0],
            [4.0, 12.0, 4.0],
            1.0,
            0,
            16,
            64.0,
            32.0,
            true,
        );
        let layer1_fp_right_arm = build_mp_box_uv(
            [-8.0, 0.0, -2.0],
            [4.0, 12.0, 4.0],
            1.0,
            40,
            16,
            64.0,
            32.0,
            false,
        );
        let layer1_fp_left_arm = build_mp_box_uv(
            [4.0, 0.0, -2.0],
            [4.0, 12.0, 4.0],
            1.0,
            40,
            16,
            64.0,
            32.0,
            true,
        );
        let layer2_torso = build_mp_box_uv(
            [-4.0, 0.0, -2.0],
            [8.0, 12.0, 4.0],
            0.5,
            16,
            16,
            64.0,
            32.0,
            false,
        );
        let layer2_right_leg = build_mp_box_uv(
            [-2.0, 0.0, -2.0],
            [4.0, 12.0, 4.0],
            0.5,
            0,
            16,
            64.0,
            32.0,
            false,
        );
        let layer2_left_leg = build_mp_box_uv(
            [-2.0, 0.0, -2.0],
            [4.0, 12.0, 4.0],
            0.5,
            0,
            16,
            64.0,
            32.0,
            true,
        );

        Self {
            layer1_head,
            layer1_torso,
            layer1_right_arm,
            layer1_left_arm,
            layer1_right_leg,
            layer1_left_leg,
            layer1_fp_right_arm,
            layer1_fp_left_arm,
            layer2_torso,
            layer2_right_leg,
            layer2_left_leg,
        }
    }

    /// Iterates over all 6 posed layer_1 armor parts with their world transforms.
    pub fn posed_layer1<'a>(&'a self, pose: &PlayerPose) -> [(&'a [BedrockQuad], Affine3x4); 6] {
        [
            (&self.layer1_head, pose.head),
            (&self.layer1_torso, pose.torso),
            (&self.layer1_right_arm, pose.right_arm),
            (&self.layer1_left_arm, pose.left_arm),
            (&self.layer1_right_leg, pose.right_leg),
            (&self.layer1_left_leg, pose.left_leg),
        ]
    }

    /// Iterates over all 3 posed layer_2 (leggings) armor parts with their world transforms.
    pub fn posed_layer2<'a>(&'a self, pose: &PlayerPose) -> [(&'a [BedrockQuad], Affine3x4); 3] {
        [
            (&self.layer2_torso, pose.torso),
            (&self.layer2_right_leg, pose.right_leg),
            (&self.layer2_left_leg, pose.left_leg),
        ]
    }
}

impl Default for ArmorRig {
    fn default() -> Self {
        Self::new()
    }
}

/// Parses a `#rrggbb` or `rrggbb` hex tint into normalized `[r, g, b]` multipliers.
pub fn parse_hex_tint(spec: &str) -> Result<[f32; 3], String> {
    let hex = spec.trim().strip_prefix('#').unwrap_or(spec.trim());
    if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("invalid hex tint {spec:?}: expected #rrggbb"));
    }
    let r = u8::from_str_radix(&hex[0..2], 16).map_err(|_| format!("invalid hex tint {spec:?}"))?;
    let g = u8::from_str_radix(&hex[2..4], 16).map_err(|_| format!("invalid hex tint {spec:?}"))?;
    let b = u8::from_str_radix(&hex[4..6], 16).map_err(|_| format!("invalid hex tint {spec:?}"))?;
    Ok([
        f32::from(r) / 255.0,
        f32::from(g) / 255.0,
        f32::from(b) / 255.0,
    ])
}

/// Returns a copy of `tex` with RGB channels multiplied by `tint`.
pub fn tint_texture(tex: &TexImage, tint: [f32; 3]) -> Arc<TexImage> {
    let pix = tex
        .pix
        .iter()
        .map(|p| Texel {
            r: (f32::from(p.r) * tint[0]).clamp(0.0, 255.0).round() as u8,
            g: (f32::from(p.g) * tint[1]).clamp(0.0, 255.0).round() as u8,
            b: (f32::from(p.b) * tint[2]).clamp(0.0, 255.0).round() as u8,
            a: p.a,
        })
        .collect();
    Arc::new(TexImage {
        w: tex.w,
        h: tex.h,
        pix,
        has_transparent: tex.has_transparent,
        has_translucent: tex.has_translucent,
        mips: Mips::default(),
    })
}

/// Loads a vanilla armor layer PNG and optionally multiplies its RGB channels by `tint`.
pub fn load_armor_texture(path: &Path, tint: Option<[f32; 3]>) -> Result<Arc<TexImage>, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("read armor texture {}: {e}", path.display()))?;
    let tex = decode_png(&bytes)
        .ok_or_else(|| format!("invalid PNG armor texture: {}", path.display()))?;
    Ok(match tint {
        Some(t) => tint_texture(&tex, t),
        None => Arc::new(tex),
    })
}

/// Loads a standard 64x64 (or legacy 64x32) Minecraft player skin PNG.
pub fn load_player_skin(path: &Path) -> Result<Arc<TexImage>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read skin {}: {e}", path.display()))?;
    let tex = decode_png(&bytes)
        .ok_or_else(|| format!("invalid PNG skin texture: {}", path.display()))?;
    if tex.w == 64 && tex.h == 32 {
        return Ok(Arc::new(upgrade_legacy_skin(&tex)));
    }
    Ok(Arc::new(tex))
}

fn upgrade_legacy_skin(src: &TexImage) -> TexImage {
    let mut pix = vec![
        Texel {
            r: 0,
            g: 0,
            b: 0,
            a: 0,
        };
        64 * 64
    ];
    for y in 0..32 {
        for x in 0..64 {
            pix[y * 64 + x] = src.pix[y * 64 + x];
        }
    }
    for dy in 0..16 {
        for dx in 0..16 {
            pix[(48 + dy) * 64 + (16 + dx)] = src.pix[(16 + dy) * 64 + dx];
            pix[(48 + dy) * 64 + (32 + dx)] = src.pix[(16 + dy) * 64 + (40 + dx)];
        }
    }
    let has_transparent = pix.iter().any(|p| p.a < 128);
    let has_translucent = pix.iter().any(|p| p.a > 0 && p.a < 255);
    TexImage {
        w: 64,
        h: 64,
        pix,
        has_transparent,
        has_translucent,
        mips: Mips::default(),
    }
}

/// Generates a clean procedural 64x64 Steve skin texture with subtle pixel shading.
pub fn default_steve_skin() -> Arc<TexImage> {
    let w = 64usize;
    let h = 64usize;
    let mut pix = vec![
        Texel {
            r: 0,
            g: 0,
            b: 0,
            a: 0,
        };
        w * h
    ];

    let set_px = |pix: &mut [Texel], x: usize, y: usize, r: u8, g: u8, b: u8| {
        if x < w && y < h {
            pix[y * w + x] = Texel { r, g, b, a: 255 };
        }
    };

    let fill_shaded = |pix: &mut [Texel],
                       x0: usize,
                       y0: usize,
                       rw: usize,
                       rh: usize,
                       base: [u8; 3],
                       grain: i16| {
        for dy in 0..rh {
            for dx in 0..rw {
                let x = x0 + dx;
                let y = y0 + dy;
                let hash = ((x.wrapping_mul(37) ^ y.wrapping_mul(73) ^ (x + y).wrapping_mul(19))
                    & 7) as i16
                    - 3;
                let delta = (hash * grain) / 3;
                pix[y * w + x] = Texel {
                    r: (i16::from(base[0]) + delta).clamp(0, 255) as u8,
                    g: (i16::from(base[1]) + delta).clamp(0, 255) as u8,
                    b: (i16::from(base[2]) + delta).clamp(0, 255) as u8,
                    a: 255,
                };
            }
        }
    };

    let skin = [196, 146, 114];
    let skin_dark = [172, 122, 92];
    let hair = [52, 35, 22];
    let shirt = [24, 152, 162];
    let shirt_shadow = [18, 128, 138];
    let denim = [56, 62, 144];
    let boot = [72, 72, 78];

    fill_shaded(&mut pix, 8, 0, 8, 8, hair, 5);
    fill_shaded(&mut pix, 16, 0, 8, 8, skin_dark, 4);
    fill_shaded(&mut pix, 0, 8, 32, 8, skin, 5);
    fill_shaded(&mut pix, 0, 8, 8, 3, hair, 5);
    fill_shaded(&mut pix, 0, 11, 2, 2, hair, 4);
    fill_shaded(&mut pix, 16, 8, 8, 3, hair, 5);
    fill_shaded(&mut pix, 22, 11, 2, 2, hair, 4);
    fill_shaded(&mut pix, 24, 8, 8, 7, hair, 5);
    fill_shaded(&mut pix, 8, 8, 8, 2, hair, 5);
    set_px(&mut pix, 8, 10, hair[0], hair[1], hair[2]);
    set_px(&mut pix, 15, 10, hair[0], hair[1], hair[2]);

    set_px(&mut pix, 9, 12, 240, 240, 245);
    set_px(&mut pix, 10, 12, 74, 68, 146);
    set_px(&mut pix, 13, 12, 74, 68, 146);
    set_px(&mut pix, 14, 12, 240, 240, 245);

    set_px(&mut pix, 11, 13, 166, 116, 86);
    set_px(&mut pix, 12, 13, 166, 116, 86);

    fill_shaded(&mut pix, 10, 14, 4, 2, [118, 78, 56], 4);
    set_px(&mut pix, 11, 14, 156, 104, 78);
    set_px(&mut pix, 12, 14, 156, 104, 78);

    fill_shaded(&mut pix, 20, 16, 8, 4, shirt, 5);
    fill_shaded(&mut pix, 28, 16, 8, 4, shirt_shadow, 4);
    fill_shaded(&mut pix, 16, 20, 24, 12, shirt, 6);
    fill_shaded(&mut pix, 16, 30, 24, 2, shirt_shadow, 4);
    set_px(&mut pix, 23, 20, skin[0], skin[1], skin[2]);
    set_px(&mut pix, 24, 20, skin[0], skin[1], skin[2]);
    set_px(&mut pix, 23, 21, skin_dark[0], skin_dark[1], skin_dark[2]);
    set_px(&mut pix, 24, 21, skin_dark[0], skin_dark[1], skin_dark[2]);

    let paint_arm = |pix: &mut [Texel], u: usize, v: usize| {
        fill_shaded(pix, u + 4, v, 4, 4, shirt, 5);
        fill_shaded(pix, u + 8, v, 4, 4, skin_dark, 4);
        fill_shaded(pix, u, v + 4, 16, 5, shirt, 6);
        fill_shaded(pix, u, v + 8, 16, 1, shirt_shadow, 4);
        fill_shaded(pix, u, v + 9, 16, 7, skin, 5);
        fill_shaded(pix, u, v + 15, 16, 1, skin_dark, 3);
    };
    paint_arm(&mut pix, 40, 16);
    paint_arm(&mut pix, 32, 48);

    let paint_sleeve = |pix: &mut [Texel], u: usize, v: usize| {
        fill_shaded(pix, u, v + 7, 16, 2, shirt, 4);
    };
    paint_sleeve(&mut pix, 40, 32);
    paint_sleeve(&mut pix, 48, 48);

    let paint_leg = |pix: &mut [Texel], u: usize, v: usize| {
        fill_shaded(pix, u + 4, v, 4, 4, denim, 5);
        fill_shaded(pix, u + 8, v, 4, 4, boot, 4);
        fill_shaded(pix, u, v + 4, 16, 10, denim, 6);
        fill_shaded(pix, u, v + 14, 16, 2, boot, 4);
    };
    paint_leg(&mut pix, 0, 16);
    paint_leg(&mut pix, 16, 48);

    Arc::new(TexImage {
        w,
        h,
        pix,
        has_transparent: true,
        has_translucent: false,
        mips: Mips::default(),
    })
}

fn build_mp_box(
    origin_px: [f64; 3],
    size_px: [f64; 3],
    inflate_px: f64,
    u: usize,
    v: usize,
) -> Vec<BedrockQuad> {
    build_mp_box_uv(origin_px, size_px, inflate_px, u, v, 64.0, 64.0, false)
}

#[allow(clippy::too_many_arguments)]
fn build_mp_box_uv(
    origin_px: [f64; 3],
    size_px: [f64; 3],
    inflate_px: f64,
    u: usize,
    v: usize,
    tex_w: f32,
    tex_h: f32,
    mirror: bool,
) -> Vec<BedrockQuad> {
    let x0 = ((origin_px[0] - inflate_px) / PIXELS_PER_BLOCK) as f32;
    let x1 = ((origin_px[0] + size_px[0] + inflate_px) / PIXELS_PER_BLOCK) as f32;
    let y0 = ((origin_px[1] - inflate_px) / PIXELS_PER_BLOCK) as f32;
    let y1 = ((origin_px[1] + size_px[1] + inflate_px) / PIXELS_PER_BLOCK) as f32;
    let z0 = ((origin_px[2] - inflate_px) / PIXELS_PER_BLOCK) as f32;
    let z1 = ((origin_px[2] + size_px[2] + inflate_px) / PIXELS_PER_BLOCK) as f32;

    let w = size_px[0].round() as usize;
    let h = size_px[1].round() as usize;
    let d = size_px[2].round() as usize;

    let uv_rect = |u0: usize, v0: usize, u1: usize, v1: usize| -> [[f32; 2]; 4] {
        let mut fu0 = u0 as f32 / tex_w;
        let fv0 = v0 as f32 / tex_h;
        let mut fu1 = u1 as f32 / tex_w;
        let fv1 = v1 as f32 / tex_h;
        if mirror {
            std::mem::swap(&mut fu0, &mut fu1);
        }
        [[fu0, fv0], [fu0, fv1], [fu1, fv1], [fu1, fv0]]
    };

    let west_uv = if mirror {
        uv_rect(u + d + w, v + d, u + d + w + d, v + d + h)
    } else {
        uv_rect(u, v + d, u + d, v + d + h)
    };
    let east_uv = if mirror {
        uv_rect(u, v + d, u + d, v + d + h)
    } else {
        uv_rect(u + d + w, v + d, u + d + w + d, v + d + h)
    };

    vec![
        BedrockQuad {
            verts: [[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]],
            uvs: uv_rect(u + d, v + d, u + d + w, v + d + h),
            normal: [0.0, 0.0, -1.0],
            double_sided: false,
            cube: 0,
        },
        BedrockQuad {
            verts: [[x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [x0, y0, z1]],
            uvs: uv_rect(u + d + w + d, v + d, u + d + w + d + w, v + d + h),
            normal: [0.0, 0.0, 1.0],
            double_sided: false,
            cube: 0,
        },
        BedrockQuad {
            verts: [[x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [x0, y0, z0]],
            uvs: west_uv,
            normal: [-1.0, 0.0, 0.0],
            double_sided: false,
            cube: 0,
        },
        BedrockQuad {
            verts: [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
            uvs: east_uv,
            normal: [1.0, 0.0, 0.0],
            double_sided: false,
            cube: 0,
        },
        BedrockQuad {
            verts: [[x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1]],
            uvs: uv_rect(u + d, v, u + d + w, v + d),
            normal: [0.0, -1.0, 0.0],
            double_sided: false,
            cube: 0,
        },
        BedrockQuad {
            verts: [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
            uvs: uv_rect(u + d + w, v + d, u + d + w + w, v),
            normal: [0.0, 1.0, 0.0],
            double_sided: false,
            cube: 0,
        },
    ]
}

fn normalize_player_bone_name(raw: &str) -> String {
    match raw.trim() {
        "right_arm" | "rightArm" => "rightArm".to_owned(),
        "left_arm" | "leftArm" => "leftArm".to_owned(),
        "right_leg" | "rightLeg" => "rightLeg".to_owned(),
        "left_leg" | "leftLeg" => "leftLeg".to_owned(),
        "torso" => "torso".to_owned(),
        "head" => "head".to_owned(),
        "body" => "body".to_owned(),
        other => {
            let mut out = String::with_capacity(other.len());
            let mut upper_next = false;
            for ch in other.chars() {
                if ch == '_' {
                    upper_next = true;
                } else if upper_next {
                    out.push(ch.to_ascii_uppercase());
                    upper_next = false;
                } else {
                    out.push(ch);
                }
            }
            out
        }
    }
}

fn parse_player_channel(val: &Value) -> Option<PlayerChannel> {
    if let Some(v) = parse_vec3_or_scalar(val) {
        return Some(PlayerChannel {
            keyframes: vec![PlayerKeyframe {
                time: 0.0,
                pre: v,
                post: v,
                easing: PlayerEasing::Linear,
            }],
        });
    }
    let obj = val.as_object()?;
    if obj.contains_key("post") || obj.contains_key("pre") || obj.contains_key("vector") {
        let kf = parse_player_keyframe(0.0, val)?;
        return Some(PlayerChannel {
            keyframes: vec![kf],
        });
    }
    let mut keyframes = Vec::with_capacity(obj.len());
    for (time_str, kf_val) in obj {
        let Ok(time) = time_str.trim().parse::<f64>() else {
            continue;
        };
        if !time.is_finite() {
            continue;
        }
        let on_tick = (time * TICKS_PER_SECOND).floor() / TICKS_PER_SECOND;
        if let Some(kf) = parse_player_keyframe(on_tick, kf_val) {
            keyframes.push(kf);
        }
    }
    if keyframes.is_empty() {
        return None;
    }
    keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
    Some(PlayerChannel { keyframes })
}

fn parse_player_keyframe(time: f64, val: &Value) -> Option<PlayerKeyframe> {
    if let Some(v) = parse_vec3_or_scalar(val) {
        return Some(PlayerKeyframe {
            time,
            pre: v,
            post: v,
            easing: PlayerEasing::Linear,
        });
    }
    let obj = val.as_object()?;
    let easing = obj
        .get("easing")
        .or_else(|| obj.get("lerp_mode"))
        .and_then(Value::as_str)
        .map_or(PlayerEasing::Linear, PlayerEasing::parse);
    let pre = obj.get("pre").and_then(parse_vec3_or_scalar);
    let post = obj
        .get("post")
        .or_else(|| obj.get("vector"))
        .and_then(parse_vec3_or_scalar);
    match (pre, post) {
        (Some(pre_v), Some(post_v)) => Some(PlayerKeyframe {
            time,
            pre: pre_v,
            post: post_v,
            easing,
        }),
        (None, Some(v)) | (Some(v), None) => Some(PlayerKeyframe {
            time,
            pre: v,
            post: v,
            easing,
        }),
        (None, None) => None,
    }
}

fn catmull_rom(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], u: f64) -> [f64; 3] {
    let u2 = u * u;
    let u3 = u2 * u;
    let mut out = [0.0; 3];
    for c in 0..3 {
        let a = 2.0 * p1[c];
        let b = -p0[c] + p2[c];
        let d = 2.0 * p0[c] - 5.0 * p1[c] + 4.0 * p2[c] - p3[c];
        let e = -p0[c] + 3.0 * p1[c] - 3.0 * p2[c] + p3[c];
        out[c] = 0.5 * (a + b * u + d * u2 + e * u3);
    }
    out
}

fn parse_vec3_or_scalar(val: &Value) -> Option<[f64; 3]> {
    if let Some(s) = as_f64(val) {
        return Some([s, s, s]);
    }
    let arr = val.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([as_f64(&arr[0])?, as_f64(&arr[1])?, as_f64(&arr[2])?])
}

fn as_f64(val: &Value) -> Option<f64> {
    match val {
        Value::Number(n) => n.as_f64().filter(|v| v.is_finite()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|v| v.is_finite()),
        _ => None,
    }
}
