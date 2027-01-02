//! Bedrock / TaCZ geometry (`geo.json` 1.10.0 and 1.12.0) and animation (`.animation.json`) loader and evaluator.

use std::collections::BTreeMap;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;
use serde_json::Value;

use crate::cloth::{LooseCube, Sway};
use crate::math::{Aabb, Affine3x4};

const PIXELS_PER_BLOCK: f64 = 16.0;

#[derive(Debug, Clone)]
pub struct BedrockQuad {
    pub verts: [[f32; 3]; 4],
    pub uvs: [[f32; 2]; 4],
    pub normal: [f32; 3],
    pub double_sided: bool,
    /// Place of the cube in the list of its bone.
    pub cube: u16,
}

#[derive(Debug, Clone)]
pub struct BedrockLocator {
    pub name: String,
    pub position: [f64; 3],
    pub rotation: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct BedrockBone {
    pub name: String,
    pub parent: Option<usize>,
    pub pivot: [f64; 3],
    pub bind_rotation: [f64; 3],
    pub quads: Vec<BedrockQuad>,
    /// Where the quads of each cube end in `quads`.
    pub cube_ends: Vec<usize>,
    /// Cubes that hang loose; their quads are in `quads` as they are sewn.
    pub loose: Vec<LooseCube>,
    pub locators: Vec<BedrockLocator>,
}

#[derive(Debug, Clone)]
pub struct BedrockModel {
    pub identifier: String,
    pub texture_width: f32,
    pub texture_height: f32,
    pub bones: Vec<BedrockBone>,
    pub bone_index: FxHashMap<String, usize>,
    pub locator_index: FxHashMap<String, (usize, usize)>,
    pub total_cubes: usize,
    pub total_quads: usize,
}

/// Evaluated first-person camera frame in world coordinates.
#[derive(Debug, Clone, Copy)]
pub struct FirstPersonCameraBasis {
    pub eye: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub forward: [f64; 3],
}

#[derive(Debug, Clone, Default)]
pub struct BedrockPose {
    pub world_mats: Vec<Affine3x4>,
    pub visible: Vec<bool>,
    pub skip_self_quads: Vec<bool>,
    pub additional_magazine_active: bool,
    /// Where `magazine` and what it holds are within it. The game draws them once more in
    /// `additional_magazine`, whatever a clip does to `magazine` itself.
    pub in_magazine: Vec<Option<Affine3x4>>,
}

/// Where a bone is within `magazine`, given where its parents are and its own transform.
fn within_magazine(
    bone: &BedrockBone,
    placed: &[Option<Affine3x4>],
    local: &Affine3x4,
) -> Option<Affine3x4> {
    if bone.name == "magazine" {
        return Some(Affine3x4::IDENTITY);
    }
    let parent = placed[bone.parent?]?;
    Some(parent.mul(local))
}

/// Pre-blended local transform delta for a single Bedrock bone.
#[derive(Debug, Clone, Copy)]
pub struct BoneSample {
    pub pos_px: [f64; 3],
    pub rot_quat: [f64; 4],
    pub scale: [f64; 3],
}

impl Default for BoneSample {
    fn default() -> Self {
        Self {
            pos_px: [0.0, 0.0, 0.0],
            rot_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

/// Manual bone visibility and transform overrides composed on top of static or animated poses.
#[derive(Debug, Clone, Default)]
pub struct BedrockPoseOverrides {
    pub hide_bones: FxHashSet<String>,
    pub show_bones: FxHashSet<String>,
    pub bone_rot: FxHashMap<String, [f64; 3]>,
    pub bone_pos: FxHashMap<String, [f64; 3]>,
}

impl BedrockPoseOverrides {
    /// Returns true when no bone visibility or transform overrides are configured.
    pub fn is_empty(&self) -> bool {
        self.hide_bones.is_empty()
            && self.show_bones.is_empty()
            && self.bone_rot.is_empty()
            && self.bone_pos.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LerpMode {
    Linear,
    CatmullRom,
    Step,
}

#[derive(Debug, Clone)]
pub struct Keyframe {
    pub time: f64,
    pub pre: [f64; 3],
    pub post: [f64; 3],
    pub lerp_mode: LerpMode,
}

#[derive(Debug, Clone, Default)]
pub struct AnimChannel {
    pub keyframes: Vec<Keyframe>,
}

#[derive(Debug, Clone, Default)]
pub struct BoneAnim {
    pub position: Option<AnimChannel>,
    pub rotation: Option<AnimChannel>,
    pub scale: Option<AnimChannel>,
}

#[derive(Debug, Clone)]
pub struct BedrockClip {
    pub name: String,
    pub length: f64,
    pub looped: bool,
    pub bones: FxHashMap<String, BoneAnim>,
}

#[derive(Debug, Clone, Default)]
pub struct BedrockAnimationSet {
    pub clips: BTreeMap<String, BedrockClip>,
}

struct RawBone {
    name: String,
    parent: Option<String>,
    pivot: [f64; 3],
    rotation: [f64; 3],
    quads: Vec<BedrockQuad>,
    locators: Vec<BedrockLocator>,
    cube_ends: Vec<usize>,
    loose: Vec<LooseCube>,
}

impl BedrockModel {
    /// Parses a Bedrock 1.10.0 or 1.12.0 geometry JSON file.
    pub fn parse(bytes: &[u8], geo_name: Option<&str>) -> Result<Self, String> {
        let root: Value =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid geo.json: {e}"))?;
        let obj = root
            .as_object()
            .ok_or_else(|| "geo.json root must be an object".to_owned())?;

        if let Some(list) = obj.get("minecraft:geometry").and_then(Value::as_array) {
            if list.is_empty() {
                return Err("geo.json contains empty minecraft:geometry array".into());
            }
            let chosen = if let Some(want) = geo_name {
                list.iter()
                    .find(|entry| {
                        entry
                            .get("description")
                            .and_then(|d| d.get("identifier"))
                            .and_then(Value::as_str)
                            == Some(want)
                    })
                    .ok_or_else(|| format!("geometry {want:?} not found in minecraft:geometry"))?
            } else {
                &list[0]
            };
            let desc = chosen.get("description").and_then(Value::as_object);
            let identifier = desc
                .and_then(|d| d.get("identifier"))
                .and_then(Value::as_str)
                .unwrap_or("geometry.model")
                .to_owned();
            let tex_w = desc
                .and_then(|d| d.get("texture_width"))
                .and_then(as_f64)
                .unwrap_or(64.0)
                .max(1.0) as f32;
            let tex_h = desc
                .and_then(|d| d.get("texture_height"))
                .and_then(as_f64)
                .unwrap_or(64.0)
                .max(1.0) as f32;
            let bones_val = chosen
                .get("bones")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let sways = chosen
                .get("sways")
                .map(FxHashMap::<String, Sway>::deserialize)
                .transpose()
                .map_err(|e| format!("sways of {identifier}: {e}"))?
                .unwrap_or_default();
            return Self::from_raw_bones(identifier, tex_w, tex_h, bones_val, &sways);
        }

        let mut candidates: Vec<(&String, &Value)> = obj
            .iter()
            .filter(|(k, v)| k.starts_with("geometry.") && v.is_object())
            .collect();
        candidates.sort_by(|a, b| a.0.cmp(b.0));
        if candidates.is_empty() {
            return Err("geo.json has neither minecraft:geometry nor geometry.* entry".into());
        }
        let (identifier, chosen) = if let Some(want) = geo_name {
            candidates
                .into_iter()
                .find(|(k, _)| k.as_str() == want)
                .ok_or_else(|| format!("geometry {want:?} not found in geo.json"))?
        } else {
            candidates[0]
        };
        let tex_w = chosen
            .get("texturewidth")
            .or_else(|| chosen.get("texture_width"))
            .and_then(as_f64)
            .unwrap_or(64.0)
            .max(1.0) as f32;
        let tex_h = chosen
            .get("textureheight")
            .or_else(|| chosen.get("texture_height"))
            .and_then(as_f64)
            .unwrap_or(64.0)
            .max(1.0) as f32;
        let bones_val = chosen
            .get("bones")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let sways = FxHashMap::default();
        Self::from_raw_bones(identifier.clone(), tex_w, tex_h, bones_val, &sways)
    }

    fn from_raw_bones(
        identifier: String,
        texture_width: f32,
        texture_height: f32,
        bones_val: &[Value],
        sways: &FxHashMap<String, Sway>,
    ) -> Result<Self, String> {
        let mut raw_bones = Vec::with_capacity(bones_val.len());
        for (idx, bval) in bones_val.iter().enumerate() {
            let Some(bobj) = bval.as_object() else {
                continue;
            };
            let name = bobj
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("bone_{idx}"));
            let parent = bobj
                .get("parent")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let pivot_px = parse_vec3(bobj.get("pivot")).unwrap_or([0.0, 0.0, 0.0]);
            let pivot = bedrock_point_to_world(pivot_px);
            let rotation = parse_vec3(bobj.get("rotation")).unwrap_or([0.0, 0.0, 0.0]);
            let bone_mirror = bobj.get("mirror").and_then(Value::as_bool).unwrap_or(false);
            let bone_inflate = bobj.get("inflate").and_then(as_f64).unwrap_or(0.0);

            let mut quads = Vec::new();
            let mut cube_ends = Vec::new();
            let mut loose = Vec::new();
            if let Some(cubes) = bobj.get("cubes").and_then(Value::as_array) {
                for cval in cubes {
                    if let Some(cobj) = cval.as_object() {
                        let earlier = quads.len();
                        bake_cube(
                            cobj,
                            bone_mirror,
                            bone_inflate,
                            texture_width,
                            texture_height,
                            &mut quads,
                        );
                        let index = cube_ends.len() as u16;
                        for quad in &mut quads[earlier..] {
                            quad.cube = index;
                        }
                        loose.extend(LooseCube::parse(cobj, index, sways)?);
                        cube_ends.push(quads.len());
                    }
                }
            }

            if let Some(mesh) = bobj.get("poly_mesh").and_then(Value::as_object) {
                let index = cube_ends.len() as u16;
                let earlier = quads.len();
                bake_poly_mesh(mesh, texture_width, texture_height, &mut quads)?;
                for quad in &mut quads[earlier..] {
                    quad.cube = index;
                }
                cube_ends.push(quads.len());
            }

            let mut locators = Vec::new();
            if let Some(loc_map) = bobj.get("locators").and_then(Value::as_object) {
                for (loc_name, lval) in loc_map {
                    if let Some((pos_px, rot)) = parse_locator(lval) {
                        locators.push(BedrockLocator {
                            name: loc_name.clone(),
                            position: bedrock_point_to_world(pos_px),
                            rotation: rot,
                        });
                    }
                }
            }

            raw_bones.push(RawBone {
                name,
                parent,
                pivot,
                rotation,
                quads,
                locators,
                cube_ends,
                loose,
            });
        }

        let order = topological_bone_order(&raw_bones);
        let mut bones = Vec::with_capacity(raw_bones.len());
        let mut bone_index = FxHashMap::default();
        let mut locator_index = FxHashMap::default();
        let mut total_cubes = 0usize;
        let mut total_quads = 0usize;

        let mut raw_opt: Vec<Option<RawBone>> = raw_bones.into_iter().map(Some).collect();
        for raw_idx in order {
            let Some(rb) = raw_opt[raw_idx].take() else {
                continue;
            };
            let new_idx = bones.len();
            let parent_idx = rb
                .parent
                .as_deref()
                .and_then(|pname| bone_index.get(pname).copied());
            total_cubes += rb.cube_ends.len();
            total_quads += rb.quads.len();
            for (loc_idx, loc) in rb.locators.iter().enumerate() {
                locator_index.insert(loc.name.clone(), (new_idx, loc_idx));
            }
            bone_index.insert(rb.name.clone(), new_idx);
            bones.push(BedrockBone {
                name: rb.name,
                parent: parent_idx,
                pivot: rb.pivot,
                bind_rotation: rb.rotation,
                quads: rb.quads,
                locators: rb.locators,
                cube_ends: rb.cube_ends,
                loose: rb.loose,
            });
        }

        Ok(Self {
            identifier,
            texture_width,
            texture_height,
            bones,
            bone_index,
            locator_index,
            total_cubes,
            total_quads,
        })
    }

    /// Evaluates hierarchical bone world matrices at `time_s`, reusing buffers in `out`.
    pub fn evaluate_pose(&self, clip: Option<&BedrockClip>, time_s: f64, out: &mut BedrockPose) {
        self.evaluate_pose_blended(clip, time_s, None, 0.0, false, out);
    }

    /// Evaluates hierarchical bone world matrices with optional base and overlay clips.
    ///
    /// When `additive` is true, overlay position and rotation deltas are added onto the base track
    /// and overlay scales are multiplied, matching TaCZ blending track semantics.
    pub fn evaluate_pose_blended(
        &self,
        base_clip: Option<&BedrockClip>,
        base_time_s: f64,
        overlay_clip: Option<&BedrockClip>,
        overlay_time_s: f64,
        additive: bool,
        out: &mut BedrockPose,
    ) {
        self.evaluate_pose_internal(
            base_clip,
            base_time_s,
            overlay_clip,
            overlay_time_s,
            additive,
            false,
            None,
            out,
        );
    }

    /// Evaluates hierarchical bone world matrices with optional clips and manual bone overrides.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_pose_with_overrides(
        &self,
        base_clip: Option<&BedrockClip>,
        base_time_s: f64,
        overlay_clip: Option<&BedrockClip>,
        overlay_time_s: f64,
        additive: bool,
        overrides: Option<&BedrockPoseOverrides>,
        out: &mut BedrockPose,
    ) {
        self.evaluate_pose_internal(
            base_clip,
            base_time_s,
            overlay_clip,
            overlay_time_s,
            additive,
            false,
            overrides,
            out,
        );
    }

    /// Evaluates bone matrices for 3rd-person rendering, keeping the weapon root anchored to the
    /// player's hand while animating mechanical sub-parts such as magazines, barrels, and bolts.
    pub fn evaluate_pose_third_person(
        &self,
        base_clip: Option<&BedrockClip>,
        base_time_s: f64,
        overlay_clip: Option<&BedrockClip>,
        overlay_time_s: f64,
        additive: bool,
        out: &mut BedrockPose,
    ) {
        self.evaluate_pose_internal(
            base_clip,
            base_time_s,
            overlay_clip,
            overlay_time_s,
            additive,
            true,
            None,
            out,
        );
    }

    /// Evaluates 3rd-person bone matrices with optional manual bone visibility and transform overrides.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_pose_third_person_with_overrides(
        &self,
        base_clip: Option<&BedrockClip>,
        base_time_s: f64,
        overlay_clip: Option<&BedrockClip>,
        overlay_time_s: f64,
        additive: bool,
        overrides: Option<&BedrockPoseOverrides>,
        out: &mut BedrockPose,
    ) {
        self.evaluate_pose_internal(
            base_clip,
            base_time_s,
            overlay_clip,
            overlay_time_s,
            additive,
            true,
            overrides,
            out,
        );
    }

    /// Evaluates hierarchical bone world matrices from pre-blended per-bone transform samples.
    pub fn evaluate_pose_from_samples(
        &self,
        samples: &FxHashMap<String, BoneSample>,
        lock_root_for_third_person: bool,
        overrides: Option<&BedrockPoseOverrides>,
        out: &mut BedrockPose,
    ) {
        out.world_mats.resize(self.bones.len(), Affine3x4::IDENTITY);
        out.visible.resize(self.bones.len(), true);
        out.skip_self_quads.resize(self.bones.len(), false);
        out.skip_self_quads.fill(false);
        out.in_magazine.resize(self.bones.len(), None);
        out.additional_magazine_active = samples.contains_key("additional_magazine");

        let active_overrides = overrides.filter(|ov| !ov.is_empty());
        let mut hidden_override = if active_overrides.is_some() {
            vec![false; self.bones.len()]
        } else {
            Vec::new()
        };

        for (i, bone) in self.bones.iter().enumerate() {
            let skip_anim = lock_root_for_third_person && is_fp_only_bone(&bone.name);
            let sample = if skip_anim {
                BoneSample::default()
            } else {
                samples.get(&bone.name).copied().unwrap_or_default()
            };
            let mut pos_px = sample.pos_px;
            let mut rot_q = quat_mul(
                bedrock_euler_quat(
                    bone.bind_rotation[0],
                    bone.bind_rotation[1],
                    bone.bind_rotation[2],
                ),
                sample.rot_quat,
            );
            let mut scale = sample.scale;

            let mut force_show = false;
            if let Some(ov) = active_overrides {
                if let Some(&dp) = ov.bone_pos.get(&bone.name) {
                    pos_px[0] += dp[0];
                    pos_px[1] += dp[1];
                    pos_px[2] += dp[2];
                }
                if let Some(&dr) = ov.bone_rot.get(&bone.name) {
                    rot_q = quat_mul(rot_q, bedrock_euler_quat(dr[0], dr[1], dr[2]));
                }
                let parent_hidden = bone
                    .parent
                    .and_then(|p| hidden_override.get(p).copied())
                    .unwrap_or(false);
                if ov.show_bones.contains(&bone.name) {
                    hidden_override[i] = false;
                    force_show = true;
                    if scale[0].abs() <= 1e-6 || scale[1].abs() <= 1e-6 || scale[2].abs() <= 1e-6 {
                        scale = [1.0, 1.0, 1.0];
                    }
                } else if ov.hide_bones.contains(&bone.name) || parent_hidden {
                    hidden_override[i] = true;
                }
            }

            let scale_visible =
                scale[0].abs() > 1e-6 && scale[1].abs() > 1e-6 && scale[2].abs() > 1e-6;
            let pos_world = bedrock_point_to_world(pos_px);
            let rot = Affine3x4::from_quat(rot_q[0], rot_q[1], rot_q[2], rot_q[3]);

            let local = Affine3x4::translation(
                bone.pivot[0] + pos_world[0],
                bone.pivot[1] + pos_world[1],
                bone.pivot[2] + pos_world[2],
            )
            .mul(&rot)
            .mul(&Affine3x4::scale(scale[0], scale[1], scale[2]))
            .mul(&Affine3x4::translation(
                -bone.pivot[0],
                -bone.pivot[1],
                -bone.pivot[2],
            ));

            let ov_hidden = hidden_override.get(i).copied().unwrap_or(false);
            if let Some(parent_idx) = bone.parent {
                out.world_mats[i] = out.world_mats[parent_idx].mul(&local);
                out.visible[i] =
                    !ov_hidden && (force_show || (out.visible[parent_idx] && scale_visible));
            } else {
                out.world_mats[i] = local;
                out.visible[i] = !ov_hidden && (force_show || scale_visible);
            }
            out.in_magazine[i] = (!ov_hidden)
                .then(|| within_magazine(bone, &out.in_magazine, &local))
                .flatten()
                .filter(|_| force_show || scale_visible || bone.name == "magazine");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_pose_internal(
        &self,
        base_clip: Option<&BedrockClip>,
        base_time_s: f64,
        overlay_clip: Option<&BedrockClip>,
        overlay_time_s: f64,
        additive: bool,
        lock_root_for_third_person: bool,
        overrides: Option<&BedrockPoseOverrides>,
        out: &mut BedrockPose,
    ) {
        out.world_mats.resize(self.bones.len(), Affine3x4::IDENTITY);
        out.visible.resize(self.bones.len(), true);
        out.skip_self_quads.resize(self.bones.len(), false);
        out.skip_self_quads.fill(false);
        out.in_magazine.resize(self.bones.len(), None);
        out.additional_magazine_active = base_clip
            .is_some_and(|c| c.bones.contains_key("additional_magazine"))
            || overlay_clip.is_some_and(|c| c.bones.contains_key("additional_magazine"));

        let base_t = base_clip.map_or(base_time_s, |c| sample_clip_time(c, base_time_s));
        let overlay_t =
            overlay_clip.map_or(overlay_time_s, |c| sample_clip_time(c, overlay_time_s));
        let active_overrides = overrides.filter(|ov| !ov.is_empty());
        let mut hidden_override = if active_overrides.is_some() {
            vec![false; self.bones.len()]
        } else {
            Vec::new()
        };

        for (i, bone) in self.bones.iter().enumerate() {
            let skip_anim = lock_root_for_third_person && is_fp_only_bone(&bone.name);
            let base_anim = if skip_anim {
                None
            } else {
                base_clip.and_then(|c| c.bones.get(&bone.name))
            };
            let mut pos_px = base_anim
                .and_then(|a| a.position.as_ref())
                .map_or([0.0, 0.0, 0.0], |ch| ch.sample(base_t, [0.0, 0.0, 0.0]));
            let mut rot_delta = base_anim
                .and_then(|a| a.rotation.as_ref())
                .map_or([0.0, 0.0, 0.0], |ch| ch.sample(base_t, [0.0, 0.0, 0.0]));
            let mut scale = base_anim
                .and_then(|a| a.scale.as_ref())
                .map_or([1.0, 1.0, 1.0], |ch| ch.sample(base_t, [1.0, 1.0, 1.0]));

            if !skip_anim && let Some(ov_anim) = overlay_clip.and_then(|c| c.bones.get(&bone.name))
            {
                if let Some(ch) = ov_anim.position.as_ref() {
                    let v = ch.sample(overlay_t, [0.0, 0.0, 0.0]);
                    if additive {
                        pos_px[0] += v[0];
                        pos_px[1] += v[1];
                        pos_px[2] += v[2];
                    } else {
                        pos_px = v;
                    }
                }
                if let Some(ch) = ov_anim.rotation.as_ref() {
                    let v = ch.sample(overlay_t, [0.0, 0.0, 0.0]);
                    if additive {
                        rot_delta[0] += v[0];
                        rot_delta[1] += v[1];
                        rot_delta[2] += v[2];
                    } else {
                        rot_delta = v;
                    }
                }
                if let Some(ch) = ov_anim.scale.as_ref() {
                    let v = ch.sample(overlay_t, [1.0, 1.0, 1.0]);
                    if additive {
                        scale[0] *= v[0];
                        scale[1] *= v[1];
                        scale[2] *= v[2];
                    } else {
                        scale = v;
                    }
                }
            }

            let mut force_show = false;
            if let Some(ov) = active_overrides {
                if let Some(&dp) = ov.bone_pos.get(&bone.name) {
                    pos_px[0] += dp[0];
                    pos_px[1] += dp[1];
                    pos_px[2] += dp[2];
                }
                if let Some(&dr) = ov.bone_rot.get(&bone.name) {
                    rot_delta[0] += dr[0];
                    rot_delta[1] += dr[1];
                    rot_delta[2] += dr[2];
                }
                let parent_hidden = bone
                    .parent
                    .and_then(|p| hidden_override.get(p).copied())
                    .unwrap_or(false);
                if ov.show_bones.contains(&bone.name) {
                    hidden_override[i] = false;
                    force_show = true;
                    if scale[0].abs() <= 1e-6 || scale[1].abs() <= 1e-6 || scale[2].abs() <= 1e-6 {
                        scale = [1.0, 1.0, 1.0];
                    }
                } else if ov.hide_bones.contains(&bone.name) || parent_hidden {
                    hidden_override[i] = true;
                }
            }

            let scale_visible =
                scale[0].abs() > 1e-6 && scale[1].abs() > 1e-6 && scale[2].abs() > 1e-6;
            let pos_world = bedrock_point_to_world(pos_px);
            let rot = bedrock_euler(
                bone.bind_rotation[0] + rot_delta[0],
                bone.bind_rotation[1] + rot_delta[1],
                bone.bind_rotation[2] + rot_delta[2],
            );

            let local = Affine3x4::translation(
                bone.pivot[0] + pos_world[0],
                bone.pivot[1] + pos_world[1],
                bone.pivot[2] + pos_world[2],
            )
            .mul(&rot)
            .mul(&Affine3x4::scale(scale[0], scale[1], scale[2]))
            .mul(&Affine3x4::translation(
                -bone.pivot[0],
                -bone.pivot[1],
                -bone.pivot[2],
            ));

            let ov_hidden = hidden_override.get(i).copied().unwrap_or(false);
            if let Some(parent_idx) = bone.parent {
                out.world_mats[i] = out.world_mats[parent_idx].mul(&local);
                out.visible[i] =
                    !ov_hidden && (force_show || (out.visible[parent_idx] && scale_visible));
            } else {
                out.world_mats[i] = local;
                out.visible[i] = !ov_hidden && (force_show || scale_visible);
            }
            out.in_magazine[i] = (!ov_hidden)
                .then(|| within_magazine(bone, &out.in_magazine, &local))
                .flatten()
                .filter(|_| force_show || scale_visible || bone.name == "magazine");
        }
    }

    /// Computes a per-bone boolean mask where each bone in `emissive_bones` and its descendants are true.
    pub fn emissive_bone_mask(&self, emissive_bones: &FxHashSet<String>) -> Vec<bool> {
        let mut mask = vec![false; self.bones.len()];
        if emissive_bones.is_empty() {
            return mask;
        }
        for (i, bone) in self.bones.iter().enumerate() {
            let parent_emissive = bone
                .parent
                .and_then(|p| mask.get(p).copied())
                .unwrap_or(false);
            mask[i] = parent_emissive || emissive_bones.contains(&bone.name);
        }
        mask
    }

    /// Evaluates a camera basis from any named bone or locator, applying an optional root transform
    /// and optional parent `camera` shake matrix.
    pub fn camera_basis_for_target(
        &self,
        pose: &BedrockPose,
        target: &str,
        root: &Affine3x4,
        camera_shake: Option<&[f64; 9]>,
    ) -> Option<FirstPersonCameraBasis> {
        let (local_mat, _) = self.mount_transform(pose, target)?;
        let world_mat = root.mul(&local_mat);
        let eye = [world_mat.0[3], world_mat.0[7], world_mat.0[11]];
        let view_lin = world_mat.linear_mat3().0;
        let combined = match camera_shake {
            Some(shake) => mul_mat3(shake, &view_lin),
            None => view_lin,
        };
        let right = normalize3([combined[0], combined[3], combined[6]]);
        let up = normalize3([combined[1], combined[4], combined[7]]);
        let forward = normalize3([-combined[2], -combined[5], -combined[8]]);
        Some(FirstPersonCameraBasis {
            eye,
            right,
            up,
            forward,
        })
    }

    /// Returns the linear 3x3 rotation of the `camera` shake bone if present in `pose`.
    pub fn camera_shake_mat3(&self, pose: &BedrockPose) -> Option<[f64; 9]> {
        let &cam_idx = self.bone_index.get("camera")?;
        let cam_mat = pose.world_mats.get(cam_idx)?;
        Some(cam_mat.linear_mat3().0)
    }

    /// Evaluates the first-person camera basis from `idle_view` or `iron_view` with optional `camera` bone shake.
    pub fn first_person_camera(
        &self,
        pose: &BedrockPose,
        ads: bool,
    ) -> Option<FirstPersonCameraBasis> {
        let shake = self.camera_shake_mat3(pose);
        if ads {
            self.camera_basis_for_target(pose, "scope_view", &Affine3x4::IDENTITY, shake.as_ref())
                .or_else(|| {
                    self.camera_basis_for_target(
                        pose,
                        "iron_view",
                        &Affine3x4::IDENTITY,
                        shake.as_ref(),
                    )
                })
        } else {
            self.camera_basis_for_target(pose, "idle_view", &Affine3x4::IDENTITY, shake.as_ref())
        }
    }

    /// Finds a named positioning bone or locator (such as `ground` or `fixed`) directly or under `positioning`.
    pub fn positioning_transform(&self, pose: &BedrockPose, name: &str) -> Option<Affine3x4> {
        if let Some((mat, _)) = self.mount_transform(pose, name) {
            return Some(mat);
        }
        let prefixed = format!("positioning/{name}");
        if let Some((mat, _)) = self.mount_transform(pose, &prefixed) {
            return Some(mat);
        }
        None
    }

    /// Evaluates the world transform of the `thirdperson_hand` bone if present.
    pub fn thirdperson_hand_transform(&self, pose: &BedrockPose) -> Option<Affine3x4> {
        self.mount_transform(pose, "thirdperson_hand")
            .map(|(mat, _)| mat)
    }

    /// Evaluates the world transform of a locator or bone mount target at the given pose.
    pub fn mount_transform(&self, pose: &BedrockPose, target: &str) -> Option<(Affine3x4, bool)> {
        if let Some(&(bone_idx, loc_idx)) = self.locator_index.get(target) {
            let loc = &self.bones[bone_idx].locators[loc_idx];
            let mat = pose.world_mats[bone_idx]
                .mul(&Affine3x4::translation(
                    loc.position[0],
                    loc.position[1],
                    loc.position[2],
                ))
                .mul(&bedrock_euler(
                    loc.rotation[0],
                    loc.rotation[1],
                    loc.rotation[2],
                ));
            return Some((mat, pose.visible[bone_idx]));
        }
        if let Some(&bone_idx) = self.bone_index.get(target) {
            let pivot = self.bones[bone_idx].pivot;
            let mat = pose.world_mats[bone_idx]
                .mul(&Affine3x4::translation(pivot[0], pivot[1], pivot[2]));
            return Some((mat, pose.visible[bone_idx]));
        }
        None
    }

    /// Anchor point inside an attachment model aligned to the host's mount frame.
    pub fn mount_anchor(&self, target: &str) -> [f64; 3] {
        for candidate in [target, "mount", "mount_pos"] {
            if let Some(&(bone_idx, loc_idx)) = self.locator_index.get(candidate) {
                return self.bones[bone_idx].locators[loc_idx].position;
            }
        }
        [0.0, 0.0, 0.0]
    }

    /// Computes the world-space AABB of all visible quads in `pose`.
    pub fn bounds(&self, pose: &BedrockPose, root: &Affine3x4) -> Option<Aabb> {
        let mut acc: Option<Aabb> = None;
        for (i, bone) in self.bones.iter().enumerate() {
            if !pose.visible.get(i).copied().unwrap_or(true) {
                continue;
            }
            let mat = root.mul(&pose.world_mats[i]);
            for q in &bone.quads {
                for v in &q.verts {
                    let (x, y, z) =
                        mat.apply_point(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
                    let b = Aabb::new(x, y, z, x, y, z);
                    acc = Some(acc.map_or(b, |cur| cur.union(b)));
                }
            }
        }
        acc
    }
}

impl BedrockAnimationSet {
    /// Parses a Bedrock `.animation.json` file containing one or more animation clips.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let root: Value =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid animation.json: {e}"))?;
        let anims = root
            .get("animations")
            .and_then(Value::as_object)
            .ok_or_else(|| "animation.json missing \"animations\" object".to_owned())?;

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
            let mut bones = FxHashMap::default();
            if let Some(bones_obj) = cobj.get("bones").and_then(Value::as_object) {
                for (bname, bval) in bones_obj {
                    let Some(bobj) = bval.as_object() else {
                        continue;
                    };
                    let position = bobj.get("position").and_then(parse_channel);
                    let rotation = bobj.get("rotation").and_then(parse_channel);
                    let scale = bobj.get("scale").and_then(parse_channel);
                    for ch in [&position, &rotation, &scale].into_iter().flatten() {
                        if let Some(last) = ch.keyframes.last() {
                            max_key_t = max_key_t.max(last.time);
                        }
                    }
                    bones.insert(
                        bname.clone(),
                        BoneAnim {
                            position,
                            rotation,
                            scale,
                        },
                    );
                }
            }
            let length = explicit_len.unwrap_or(max_key_t).max(0.0);
            clips.insert(
                name.clone(),
                BedrockClip {
                    name: name.clone(),
                    length,
                    looped,
                    bones,
                },
            );
        }

        Ok(Self { clips })
    }
}

impl AnimChannel {
    /// Samples the channel at timestamp `t` (seconds) using step, linear, or Catmull-Rom interpolation.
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
        let u = ((t - k0.time) / dt).clamp(0.0, 1.0);
        if k0.lerp_mode == LerpMode::Step {
            return k0.post;
        }
        if k0.lerp_mode == LerpMode::CatmullRom || k1.lerp_mode == LerpMode::CatmullRom {
            let p1 = k0.post;
            let p2 = k1.pre;
            let p0 = if i > 0 { keys[i - 1].post } else { p1 };
            let p3 = if j + 1 < keys.len() {
                keys[j + 1].pre
            } else {
                p2
            };
            return catmull_rom_vec3(p0, p1, p2, p3, u);
        }
        [
            k0.post[0] + (k1.pre[0] - k0.post[0]) * u,
            k0.post[1] + (k1.pre[1] - k0.post[1]) * u,
            k0.post[2] + (k1.pre[2] - k0.post[2]) * u,
        ]
    }
}

fn catmull_rom_vec3(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], u: f64) -> [f64; 3] {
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

pub fn bedrock_point_to_world(px: [f64; 3]) -> [f64; 3] {
    [
        -px[0] / PIXELS_PER_BLOCK,
        px[1] / PIXELS_PER_BLOCK,
        px[2] / PIXELS_PER_BLOCK,
    ]
}

pub fn bedrock_euler(rx_deg: f64, ry_deg: f64, rz_deg: f64) -> Affine3x4 {
    let rx = Affine3x4::from_axis_angle(1.0, 0.0, 0.0, (-rx_deg).to_radians());
    let ry = Affine3x4::from_axis_angle(0.0, 1.0, 0.0, (-ry_deg).to_radians());
    let rz = Affine3x4::from_axis_angle(0.0, 0.0, 1.0, rz_deg.to_radians());
    rz.mul(&ry).mul(&rx)
}

/// Converts Bedrock Euler angles (degrees) into a unit quaternion `[x, y, z, w]` matching `bedrock_euler`.
pub fn bedrock_euler_quat(rx_deg: f64, ry_deg: f64, rz_deg: f64) -> [f64; 4] {
    let hx = (-rx_deg).to_radians() * 0.5;
    let hy = (-ry_deg).to_radians() * 0.5;
    let hz = rz_deg.to_radians() * 0.5;
    let qx = [hx.sin(), 0.0, 0.0, hx.cos()];
    let qy = [0.0, hy.sin(), 0.0, hy.cos()];
    let qz = [0.0, 0.0, hz.sin(), hz.cos()];
    quat_mul(qz, quat_mul(qy, qx))
}

/// Multiplies two quaternions `[x, y, z, w]` in Hamilton order.
pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

/// Spherically interpolates between two unit quaternions `[x, y, z, w]`.
pub fn quat_slerp(a: [f64; 4], mut b: [f64; 4], t: f64) -> [f64; 4] {
    let t = t.clamp(0.0, 1.0);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        b = [-b[0], -b[1], -b[2], -b[3]];
        dot = -dot;
    }
    let (w0, w1) = if 1.0 - dot > 1e-6 {
        let theta = dot.clamp(-1.0, 1.0).acos();
        let inv_sin = 1.0 / theta.sin();
        (
            ((1.0 - t) * theta).sin() * inv_sin,
            (t * theta).sin() * inv_sin,
        )
    } else {
        (1.0 - t, t)
    };
    let out = [
        w0 * a[0] + w1 * b[0],
        w0 * a[1] + w1 * b[1],
        w0 * a[2] + w1 * b[2],
        w0 * a[3] + w1 * b[3],
    ];
    let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
    if len < 1e-12 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [out[0] / len, out[1] / len, out[2] / len, out[3] / len]
    }
}

/// Maps `time_s` into the clip's valid playback range, wrapping when looped and clamping otherwise.
pub fn sample_clip_time(clip: &BedrockClip, time_s: f64) -> f64 {
    if clip.length <= 1e-6 {
        0.0
    } else if clip.looped {
        time_s.rem_euclid(clip.length)
    } else {
        time_s.clamp(0.0, clip.length)
    }
}

/// Returns whether a TaCZ animation clip runs on an additive blending track by default.
pub fn is_default_additive_clip(clip_name: &str) -> bool {
    let lower = clip_name.to_ascii_lowercase();
    lower == "idle" || lower == "shoot" || lower.starts_with("run") || lower.starts_with("walk_")
}

fn is_fp_only_bone(name: &str) -> bool {
    matches!(
        name,
        "root"
            | "gun"
            | "camera"
            | "idle_view"
            | "iron_view"
            | "righthand"
            | "righthand_pos"
            | "lefthand"
            | "lefthand_pos"
            | "r"
            | "l"
    )
}

fn mul_mat3(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-12 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

fn topological_bone_order(bones: &[RawBone]) -> Vec<usize> {
    let name_to_idx: FxHashMap<&str, usize> = bones
        .iter()
        .enumerate()
        .map(|(i, b)| (b.name.as_str(), i))
        .collect();
    let mut state = vec![0u8; bones.len()];
    let mut order = Vec::with_capacity(bones.len());

    fn visit(
        idx: usize,
        bones: &[RawBone],
        name_to_idx: &FxHashMap<&str, usize>,
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) {
        if state[idx] != 0 {
            return;
        }
        state[idx] = 1;
        if let Some(parent_name) = bones[idx].parent.as_deref()
            && let Some(&parent_idx) = name_to_idx.get(parent_name)
        {
            visit(parent_idx, bones, name_to_idx, state, order);
        }
        state[idx] = 2;
        order.push(idx);
    }

    for i in 0..bones.len() {
        visit(i, bones, &name_to_idx, &mut state, &mut order);
    }
    order
}

fn bake_cube(
    cobj: &serde_json::Map<String, Value>,
    bone_mirror: bool,
    bone_inflate: f64,
    tex_w: f32,
    tex_h: f32,
    out: &mut Vec<BedrockQuad>,
) {
    let Some(origin) = parse_vec3(cobj.get("origin")) else {
        return;
    };
    let Some(size) = parse_vec3(cobj.get("size")) else {
        return;
    };
    let inflate = cobj.get("inflate").and_then(as_f64).unwrap_or(bone_inflate);
    let mirror = cobj
        .get("mirror")
        .and_then(Value::as_bool)
        .unwrap_or(bone_mirror);

    let x0 = (-(origin[0] + size[0]) - inflate) / PIXELS_PER_BLOCK;
    let x1 = (-origin[0] + inflate) / PIXELS_PER_BLOCK;
    let y0 = (origin[1] - inflate) / PIXELS_PER_BLOCK;
    let y1 = (origin[1] + size[1] + inflate) / PIXELS_PER_BLOCK;
    let z0 = (origin[2] - inflate) / PIXELS_PER_BLOCK;
    let z1 = (origin[2] + size[2] + inflate) / PIXELS_PER_BLOCK;

    let cube_xform = if let Some(rot) = parse_vec3(cobj.get("rotation")) {
        let piv_px = parse_vec3(cobj.get("pivot")).unwrap_or([0.0, 0.0, 0.0]);
        let piv = bedrock_point_to_world(piv_px);
        Some(
            Affine3x4::translation(piv[0], piv[1], piv[2])
                .mul(&bedrock_euler(rot[0], rot[1], rot[2]))
                .mul(&Affine3x4::translation(-piv[0], -piv[1], -piv[2])),
        )
    } else {
        None
    };

    let flat_x = (x1 - x0).abs() < 1e-6;
    let flat_y = (y1 - y0).abs() < 1e-6;
    let flat_z = (z1 - z0).abs() < 1e-6;
    let double_sided = flat_x || flat_y || flat_z;

    struct CubeFace {
        name: &'static str,
        corners: [[f64; 3]; 4],
        normal: [f64; 3],
        has_area: bool,
    }

    let faces = [
        CubeFace {
            name: "north",
            corners: [[x1, y1, z0], [x1, y0, z0], [x0, y0, z0], [x0, y1, z0]],
            normal: [0.0, 0.0, -1.0],
            has_area: !flat_x && !flat_y,
        },
        CubeFace {
            name: "south",
            corners: [[x0, y1, z1], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1]],
            normal: [0.0, 0.0, 1.0],
            has_area: !flat_x && !flat_y,
        },
        CubeFace {
            name: "east",
            corners: [[x1, y1, z1], [x1, y0, z1], [x1, y0, z0], [x1, y1, z0]],
            normal: [1.0, 0.0, 0.0],
            has_area: !flat_y && !flat_z,
        },
        CubeFace {
            name: "west",
            corners: [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]],
            normal: [-1.0, 0.0, 0.0],
            has_area: !flat_y && !flat_z,
        },
        CubeFace {
            name: "up",
            corners: [[x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [x0, y1, z1]],
            normal: [0.0, 1.0, 0.0],
            has_area: !flat_x && !flat_z,
        },
        CubeFace {
            name: "down",
            corners: [[x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [x0, y0, z0]],
            normal: [0.0, -1.0, 0.0],
            has_area: !flat_x && !flat_z,
        },
    ];

    match cobj.get("uv") {
        Some(Value::Object(uv_map)) => {
            for face in faces {
                if !face.has_area {
                    continue;
                }
                let Some(fval) = uv_map.get(face.name).and_then(Value::as_object) else {
                    continue;
                };
                let Some(uv_pos) = parse_vec2(fval.get("uv")) else {
                    continue;
                };
                let default_uv_size = match face.name {
                    "north" | "south" => [size[0], size[1]],
                    "east" | "west" => [size[2], size[1]],
                    _ => [size[0], size[2]],
                };
                let uv_size = parse_vec2(fval.get("uv_size")).unwrap_or(default_uv_size);
                if uv_size[0].abs() < 1e-6 || uv_size[1].abs() < 1e-6 {
                    continue;
                }
                let uv_rot = fval
                    .get("uv_rotation")
                    .and_then(as_f64)
                    .map(|v| (v.round() as i32).rem_euclid(360) as u16)
                    .unwrap_or(0);
                let u0 = uv_pos[0] as f32 / tex_w;
                let v0 = uv_pos[1] as f32 / tex_h;
                let u1 = (uv_pos[0] + uv_size[0]) as f32 / tex_w;
                let v1 = (uv_pos[1] + uv_size[1]) as f32 / tex_h;
                let uvs = rotated_quad_uvs(u0, v0, u1, v1, uv_rot);
                out.push(transform_quad(
                    face.corners,
                    uvs,
                    face.normal,
                    cube_xform.as_ref(),
                    double_sided,
                ));
            }
        }
        uv_opt => {
            let uv = uv_opt.and_then(parse_vec2_val).unwrap_or([0.0, 0.0]);
            let u = uv[0].floor();
            let v = uv[1].floor();
            let w = size[0].floor().max(0.0);
            let h = size[1].floor().max(0.0);
            let d = size[2].floor().max(0.0);

            let box_uvs: [[f64; 4]; 6] = [
                [u + d, v + d, u + d + w, v + d + h],
                [u + d + w + d, v + d, u + d + w + d + w, v + d + h],
                if mirror {
                    [u + d + w, v + d, u + d + w + d, v + d + h]
                } else {
                    [u, v + d, u + d, v + d + h]
                },
                if mirror {
                    [u, v + d, u + d, v + d + h]
                } else {
                    [u + d + w, v + d, u + d + w + d, v + d + h]
                },
                [u + d, v, u + d + w, v + d],
                [u + d + w, v + d, u + d + w + w, v],
            ];

            for (fi, face) in faces.into_iter().enumerate() {
                if !face.has_area {
                    continue;
                }
                let [mut bu0, bv0, mut bu1, bv1] = box_uvs[fi];
                if mirror {
                    std::mem::swap(&mut bu0, &mut bu1);
                }
                let u0 = bu0 as f32 / tex_w;
                let v0 = bv0 as f32 / tex_h;
                let u1 = bu1 as f32 / tex_w;
                let v1 = bv1 as f32 / tex_h;
                let uvs = [[u0, v0], [u0, v1], [u1, v1], [u1, v0]];
                out.push(transform_quad(
                    face.corners,
                    uvs,
                    face.normal,
                    cube_xform.as_ref(),
                    double_sided,
                ));
            }
        }
    }
}

/// The faces of a Bedrock `poly_mesh`, each with the mean of the normals at its corners.
fn bake_poly_mesh(
    mesh: &serde_json::Map<String, Value>,
    tex_w: f32,
    tex_h: f32,
    out: &mut Vec<BedrockQuad>,
) -> Result<(), String> {
    fn rows<'a>(
        mesh: &'a serde_json::Map<String, Value>,
        name: &str,
    ) -> Result<&'a Vec<Value>, String> {
        mesh.get(name)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("poly_mesh has no list of {name}"))
    }
    let points = |name: &str| -> Result<Vec<[f64; 3]>, String> {
        rows(mesh, name)?
            .iter()
            .map(|row| parse_vec3(Some(row)).ok_or_else(|| format!("poly_mesh has bad {name}")))
            .collect()
    };
    let positions = points("positions")?;
    let normals = points("normals")?;
    let uvs: Vec<[f64; 2]> = rows(mesh, "uvs")?
        .iter()
        .map(|row| parse_vec2(Some(row)).ok_or("poly_mesh has bad uvs"))
        .collect::<Result<_, _>>()?;
    let normalized = mesh
        .get("normalized_uvs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let (wide, high) = if normalized {
        (1.0, 1.0)
    } else {
        (tex_w, tex_h)
    };
    for poly in rows(mesh, "polys")? {
        let corners: Vec<[usize; 3]> = poly
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|corner| parse_vec3(Some(corner)))
            .map(|corner| corner.map(|index| index as usize))
            .collect();
        if !(3..=4).contains(&corners.len()) {
            return Err("a face of a poly_mesh has to have three or four corners".into());
        }
        let mut verts = [[0.0f32; 3]; 4];
        let mut places = [[0.0f32; 2]; 4];
        let mut sum = [0.0f64; 3];
        for k in 0..4 {
            let [p, n, t] = corners[k.min(corners.len() - 1)];
            let (Some(p), Some(n), Some(t)) = (positions.get(p), normals.get(n), uvs.get(t)) else {
                return Err("a face of a poly_mesh points past its lists".into());
            };
            verts[k] = bedrock_point_to_world(*p).map(|v| v as f32);
            places[k] = [t[0] as f32 / wide, t[1] as f32 / high];
            sum = [sum[0] - n[0], sum[1] + n[1], sum[2] + n[2]];
        }
        out.push(BedrockQuad {
            verts,
            uvs: places,
            normal: normalize3(sum).map(|v| v as f32),
            double_sided: false,
            cube: 0,
        });
    }
    Ok(())
}

fn rotated_quad_uvs(u0: f32, v0: f32, u1: f32, v1: f32, rot: u16) -> [[f32; 2]; 4] {
    let base = [[u0, v0], [u0, v1], [u1, v1], [u1, v0]];
    match rot {
        90 => [base[1], base[2], base[3], base[0]],
        180 => [base[2], base[3], base[0], base[1]],
        270 => [base[3], base[0], base[1], base[2]],
        _ => base,
    }
}

fn transform_quad(
    corners: [[f64; 3]; 4],
    uvs: [[f32; 2]; 4],
    normal: [f64; 3],
    xform: Option<&Affine3x4>,
    double_sided: bool,
) -> BedrockQuad {
    let mut verts = [[0.0f32; 3]; 4];
    for (i, c) in corners.iter().enumerate() {
        let (x, y, z) = match xform {
            Some(m) => m.apply_point(c[0], c[1], c[2]),
            None => (c[0], c[1], c[2]),
        };
        verts[i] = [x as f32, y as f32, z as f32];
    }
    let (nx, ny, nz) = match xform {
        Some(m) => m.apply_dir(normal[0], normal[1], normal[2]),
        None => (normal[0], normal[1], normal[2]),
    };
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
    BedrockQuad {
        verts,
        uvs,
        normal: [(nx / len) as f32, (ny / len) as f32, (nz / len) as f32],
        double_sided,
        cube: 0,
    }
}

fn parse_locator(val: &Value) -> Option<([f64; 3], [f64; 3])> {
    if let Some(arr) = parse_vec3(Some(val)) {
        return Some((arr, [0.0, 0.0, 0.0]));
    }
    let obj = val.as_object()?;
    let offset = parse_vec3(obj.get("offset")).unwrap_or([0.0, 0.0, 0.0]);
    let rot = parse_vec3(obj.get("rotation")).unwrap_or([0.0, 0.0, 0.0]);
    Some((offset, rot))
}

fn parse_channel(val: &Value) -> Option<AnimChannel> {
    if let Some(v) = parse_vec3_or_scalar(val) {
        return Some(AnimChannel {
            keyframes: vec![Keyframe {
                time: 0.0,
                pre: v,
                post: v,
                lerp_mode: LerpMode::Linear,
            }],
        });
    }
    let obj = val.as_object()?;
    if obj.contains_key("post") || obj.contains_key("pre") || obj.contains_key("vector") {
        let kf = parse_keyframe_value(0.0, val)?;
        return Some(AnimChannel {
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
        if let Some(kf) = parse_keyframe_value(time, kf_val) {
            keyframes.push(kf);
        }
    }
    if keyframes.is_empty() {
        return None;
    }
    keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
    Some(AnimChannel { keyframes })
}

fn parse_keyframe_value(time: f64, val: &Value) -> Option<Keyframe> {
    if let Some(v) = parse_vec3_or_scalar(val) {
        return Some(Keyframe {
            time,
            pre: v,
            post: v,
            lerp_mode: LerpMode::Linear,
        });
    }
    let obj = val.as_object()?;
    let lerp_mode = match obj.get("lerp_mode").and_then(Value::as_str) {
        Some(s) if s.eq_ignore_ascii_case("catmullrom") => LerpMode::CatmullRom,
        Some(s) if s.eq_ignore_ascii_case("step") => LerpMode::Step,
        _ => LerpMode::Linear,
    };
    let pre = obj.get("pre").and_then(parse_vec3_or_scalar);
    let post = obj
        .get("post")
        .or_else(|| obj.get("vector"))
        .and_then(parse_vec3_or_scalar);
    match (pre, post) {
        (Some(pre_v), Some(post_v)) => Some(Keyframe {
            time,
            pre: pre_v,
            post: post_v,
            lerp_mode,
        }),
        (None, Some(v)) | (Some(v), None) => Some(Keyframe {
            time,
            pre: v,
            post: v,
            lerp_mode,
        }),
        (None, None) => None,
    }
}

fn parse_vec3_or_scalar(val: &Value) -> Option<[f64; 3]> {
    if let Some(s) = as_f64(val) {
        return Some([s, s, s]);
    }
    parse_vec3(Some(val))
}

fn parse_vec3(val: Option<&Value>) -> Option<[f64; 3]> {
    let arr = val?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([as_f64(&arr[0])?, as_f64(&arr[1])?, as_f64(&arr[2])?])
}

fn parse_vec2(val: Option<&Value>) -> Option<[f64; 2]> {
    parse_vec2_val(val?)
}

fn parse_vec2_val(val: &Value) -> Option<[f64; 2]> {
    let arr = val.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    Some([as_f64(&arr[0])?, as_f64(&arr[1])?])
}

fn as_f64(val: &Value) -> Option<f64> {
    match val {
        Value::Number(n) => n.as_f64().filter(|v| v.is_finite()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|v| v.is_finite()),
        _ => None,
    }
}
