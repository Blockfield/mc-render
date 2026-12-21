//! TaCZ functional bone visibility, 1st-person default state machine, 3rd-person layered
//! PlayerAnimator state machine, and timeline scenario simulator.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;

use crate::bedrock::{
    BedrockAnimationSet, BedrockClip, BedrockModel, BedrockPose, BedrockPoseOverrides, BoneSample,
    bedrock_euler_quat, quat_mul, quat_slerp,
};
use crate::player::{
    PlayerAnimFrame, PlayerAnimationSet, PlayerBoneSample, PlayerClip, PlayerPose, VanillaStance,
    evaluate_player_pose_from_frame, sample_player_clip_time,
};

const BASE_WALK_SPEED_BPS: f64 = 4.317;
const SPRINT_SPEED_MULT: f64 = 1.3;
const CROUCH_SPEED_MULT: f64 = 0.3;
const LIE_SPEED_MULT: f64 = 0.3;
const WALK_DIST_PER_BLOCK: f64 = 0.6;
const PLAYER_ANIM_FADE_S: f64 = 0.4;
const SIM_HZ: f64 = 120.0;
const SIM_DT: f64 = 1.0 / SIM_HZ;

/// Runtime weapon state controlling TaCZ `GunModelConstant` bone visibility rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GunState {
    pub ammo: u32,
    pub has_bullet_in_barrel: bool,
    pub extended_mag_level: u8,
    pub has_scope: bool,
    pub show_mount: bool,
    pub has_grip: bool,
    pub has_laser: bool,
    pub has_muzzle: bool,
    pub show_muzzle: bool,
    pub has_stock: bool,
}

impl Default for GunState {
    fn default() -> Self {
        Self {
            ammo: 1,
            has_bullet_in_barrel: false,
            extended_mag_level: 0,
            has_scope: false,
            show_mount: false,
            has_grip: false,
            has_laser: false,
            has_muzzle: false,
            show_muzzle: false,
            has_stock: false,
        }
    }
}

impl GunState {
    /// Updates attachment slot flags based on mounted attachment target names.
    pub fn apply_attachment_targets(&mut self, targets: &[&str]) {
        for &target in targets {
            match target {
                "scope_pos" => self.has_scope = true,
                "grip_pos" => self.has_grip = true,
                "laser_pos" => self.has_laser = true,
                "muzzle_pos" => self.has_muzzle = true,
                "stock_pos" => self.has_stock = true,
                _ => {}
            }
        }
    }

    /// Returns whether the weapon has no ammo in either barrel or magazine.
    pub fn is_no_ammo(&self) -> bool {
        !self.has_bullet_in_barrel && self.ammo == 0
    }

    /// Applies TaCZ `BedrockGunModel` bone visibility and placeholder-cube skip rules onto `pose`.
    pub fn apply_visibility(
        &self,
        model: &BedrockModel,
        overrides: &BedrockPoseOverrides,
        pose: &mut BedrockPose,
    ) {
        pose.visible.resize(model.bones.len(), true);
        pose.skip_self_quads.resize(model.bones.len(), false);
        pose.skip_self_quads.fill(false);

        let mut hidden_by_rule = vec![false; model.bones.len()];

        for (i, bone) in model.bones.iter().enumerate() {
            let name = bone.name.as_str();
            let forced_show = overrides.show_bones.contains(name);
            let forced_hide = overrides.hide_bones.contains(name);

            if is_functional_placeholder_bone(name) && !forced_show {
                pose.skip_self_quads[i] = true;
            }

            let parent_hidden = bone
                .parent
                .and_then(|p| hidden_by_rule.get(p).copied())
                .unwrap_or(false);

            if forced_show {
                hidden_by_rule[i] = false;
                continue;
            }
            if forced_hide || parent_hidden {
                hidden_by_rule[i] = true;
                pose.visible[i] = false;
                continue;
            }

            let rule_visible = match name {
                "bullet_in_barrel" => self.has_bullet_in_barrel,
                "bullet_in_mag" | "bullet_chain" => self.ammo > 0,
                "additional_magazine" => pose.additional_magazine_active,
                "mag_standard" | "extended_mag_default" => self.extended_mag_level == 0,
                "mag_extended_1" => self.extended_mag_level == 1,
                "mag_extended_2" => self.extended_mag_level == 2,
                "mag_extended_3" => self.extended_mag_level == 3,
                "sight" | "carry" => !self.has_scope,
                "sight_folded" => self.has_scope,
                "mount" => self.has_scope && self.show_mount,
                "handguard_default" => !self.has_grip && !self.has_laser,
                "handguard_tactical" => self.has_grip || self.has_laser,
                "muzzle_default" => !self.has_muzzle || self.show_muzzle,
                "grip_default" => !self.has_grip,
                "stock_default" => !self.has_stock,
                "laser_default" => !self.has_laser,
                _ => true,
            };

            if !rule_visible {
                hidden_by_rule[i] = true;
                pose.visible[i] = false;
            } else if let Some(parent_idx) = bone.parent
                && model.bones[parent_idx].name == "attachment_adapter"
            {
                hidden_by_rule[i] = true;
                pose.visible[i] = false;
            }
        }
    }
}

/// Returns true for TaCZ functional bones whose Blockbench placeholder cubes are replaced at render time.
pub fn is_functional_placeholder_bone(name: &str) -> bool {
    matches!(
        name,
        "lefthand_pos"
            | "righthand_pos"
            | "muzzle_flash"
            | "scope_pos"
            | "muzzle_pos"
            | "grip_pos"
            | "stock_pos"
            | "laser_pos"
            | "extended_mag_pos"
    )
}

/// Timing and movement parameters parsed from a TaCZ `*_data.json` file.
#[derive(Debug, Clone)]
pub struct GunDataParams {
    pub ammo_amount: u32,
    pub open_bolt: bool,
    pub can_slide: bool,
    pub draw_time: f64,
    pub put_away_time: f64,
    pub aim_time: f64,
    pub sprint_time: f64,
    pub reload_feed_empty: f64,
    pub reload_feed_tactical: f64,
    pub move_speed_base: f64,
    pub move_speed_aim: f64,
    pub move_speed_reload: f64,
    pub iron_zoom: f64,
    pub rpm: f64,
}

impl Default for GunDataParams {
    fn default() -> Self {
        Self {
            ammo_amount: 1,
            open_bolt: true,
            can_slide: true,
            draw_time: 0.7,
            put_away_time: 0.45,
            aim_time: 0.25,
            sprint_time: 0.25,
            reload_feed_empty: 2.0,
            reload_feed_tactical: 1.5,
            move_speed_base: 0.0,
            move_speed_aim: -0.2,
            move_speed_reload: -0.15,
            iron_zoom: 1.25,
            rpm: 300.0,
        }
    }
}

impl GunDataParams {
    /// Parses TaCZ gun data JSON (e.g. `rpg7_data.json` or `m79_data.json`).
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let root: Value =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid gun data json: {e}"))?;
        let obj = root
            .as_object()
            .ok_or_else(|| "gun data root must be an object".to_owned())?;
        let mut p = Self::default();
        if let Some(v) = obj.get("ammo_amount").and_then(Value::as_u64) {
            p.ammo_amount = v as u32;
        }
        if let Some(bolt) = obj.get("bolt").and_then(Value::as_str) {
            p.open_bolt = bolt.eq_ignore_ascii_case("open_bolt");
        }
        if let Some(v) = obj.get("can_slide").and_then(Value::as_bool) {
            p.can_slide = v;
        }
        if let Some(v) = obj.get("draw_time").and_then(Value::as_f64) {
            p.draw_time = v.max(0.0);
        }
        if let Some(v) = obj.get("put_away_time").and_then(Value::as_f64) {
            p.put_away_time = v.max(0.0);
        }
        if let Some(v) = obj.get("aim_time").and_then(Value::as_f64) {
            p.aim_time = v.max(0.01);
        }
        if let Some(v) = obj.get("sprint_time").and_then(Value::as_f64) {
            p.sprint_time = v.max(0.0);
        }
        if let Some(v) = obj.get("rpm").and_then(Value::as_f64) {
            p.rpm = v.max(1.0);
        }
        if let Some(feed) = obj
            .get("reload")
            .and_then(|r| r.get("feed"))
            .and_then(Value::as_object)
        {
            if let Some(v) = feed.get("empty").and_then(Value::as_f64) {
                p.reload_feed_empty = v.max(0.0);
            }
            if let Some(v) = feed.get("tactical").and_then(Value::as_f64) {
                p.reload_feed_tactical = v.max(0.0);
            }
        }
        if let Some(ms) = obj.get("movement_speed").and_then(Value::as_object) {
            if let Some(v) = ms.get("base").and_then(Value::as_f64) {
                p.move_speed_base = v;
            }
            if let Some(v) = ms.get("aim").and_then(Value::as_f64) {
                p.move_speed_aim = v;
            }
            if let Some(v) = ms.get("reload").and_then(Value::as_f64) {
                p.move_speed_reload = v;
            }
        }
        Ok(p)
    }

    fn shoot_interval_s(&self) -> f64 {
        (60.0 / self.rpm.max(1.0)).max(0.05)
    }
}

/// Merges fallback default animation clips (such as `rifle_default.animation.json`) into `primary`
/// without overwriting clips already defined by the weapon.
pub fn merge_default_animations(
    primary: &BedrockAnimationSet,
    defaults: &BedrockAnimationSet,
) -> BedrockAnimationSet {
    let mut clips: BTreeMap<String, BedrockClip> = primary.clips.clone();
    for (name, clip) in &defaults.clips {
        clips.entry(name.clone()).or_insert_with(|| clip.clone());
    }
    BedrockAnimationSet { clips }
}

/// Playback mode matching TaCZ `ObjectAnimation.PlayType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayType {
    Loop,
    PlayOnceStop,
    PlayOnceHold,
}

#[derive(Debug, Clone, Copy)]
struct BoneChannelSnapshot {
    pos: Option<[f64; 3]>,
    rot: Option<[f64; 4]>,
    scale: Option<[f64; 3]>,
}

#[derive(Debug, Clone)]
struct TrackTransition {
    from_channels: FxHashMap<String, BoneChannelSnapshot>,
    to: Box<TrackRunner>,
    elapsed_s: f64,
    duration_s: f64,
}

#[derive(Debug, Clone)]
struct TrackRunner {
    clip_name: String,
    play_type: PlayType,
    progress_s: f64,
    running: bool,
    holding: bool,
    stopped: bool,
    transition: Option<TrackTransition>,
}

impl TrackRunner {
    fn new(clip_name: String, play_type: PlayType) -> Self {
        Self {
            clip_name,
            play_type,
            progress_s: 0.0,
            running: true,
            holding: false,
            stopped: false,
            transition: None,
        }
    }

    fn is_stopped(&self) -> bool {
        self.stopped && self.transition.is_none()
    }

    fn is_holding(&self) -> bool {
        self.holding && self.transition.is_none()
    }

    fn clip_len(anims: &BedrockAnimationSet, clip_name: &str) -> f64 {
        anims.clips.get(clip_name).map_or(0.0, |c| c.length)
    }

    fn sample_raw_channels(
        &self,
        anims: &BedrockAnimationSet,
    ) -> FxHashMap<String, BoneChannelSnapshot> {
        let mut out = FxHashMap::default();
        if let Some(ref tr) = self.transition {
            let u = ease_out_cubic((tr.elapsed_s / tr.duration_s.max(1e-6)).clamp(0.0, 1.0));
            let to_map = tr.to.sample_raw_channels(anims);
            for (bone, from_snap) in &tr.from_channels {
                if let Some(to_snap) = to_map.get(bone) {
                    out.insert(
                        bone.clone(),
                        BoneChannelSnapshot {
                            pos: blend_opt_vec3(from_snap.pos, to_snap.pos, [0.0, 0.0, 0.0], u),
                            rot: blend_opt_quat(from_snap.rot, to_snap.rot, u),
                            scale: blend_opt_vec3(
                                from_snap.scale,
                                to_snap.scale,
                                [1.0, 1.0, 1.0],
                                u,
                            ),
                        },
                    );
                } else {
                    out.insert(
                        bone.clone(),
                        BoneChannelSnapshot {
                            pos: from_snap.pos.map(|p| lerp3(p, [0.0, 0.0, 0.0], u)),
                            rot: from_snap
                                .rot
                                .map(|q| quat_slerp(q, [0.0, 0.0, 0.0, 1.0], u)),
                            scale: from_snap.scale.map(|s| lerp3(s, [1.0, 1.0, 1.0], u)),
                        },
                    );
                }
            }
            for (bone, to_snap) in &to_map {
                if !tr.from_channels.contains_key(bone) {
                    out.insert(bone.clone(), *to_snap);
                }
            }
            return out;
        }

        if self.stopped {
            return out;
        }
        let Some(clip) = anims.clips.get(&self.clip_name) else {
            return out;
        };
        let t = if clip.length <= 1e-6 {
            0.0
        } else if self.play_type == PlayType::Loop {
            self.progress_s.rem_euclid(clip.length)
        } else {
            self.progress_s.clamp(0.0, clip.length)
        };
        for (bone, anim) in &clip.bones {
            let pos = anim
                .position
                .as_ref()
                .map(|ch| ch.sample(t, [0.0, 0.0, 0.0]));
            let rot = anim.rotation.as_ref().map(|ch| {
                let r = ch.sample(t, [0.0, 0.0, 0.0]);
                bedrock_euler_quat(r[0], r[1], r[2])
            });
            let scale = anim.scale.as_ref().map(|ch| ch.sample(t, [1.0, 1.0, 1.0]));
            out.insert(bone.clone(), BoneChannelSnapshot { pos, rot, scale });
        }
        out
    }

    fn advance(&mut self, dt: f64, anims: &BedrockAnimationSet) {
        if let Some(mut tr) = self.transition.take() {
            tr.elapsed_s += dt;
            tr.to.advance(dt, anims);
            if tr.elapsed_s >= tr.duration_s {
                *self = *tr.to;
            } else {
                self.transition = Some(tr);
            }
            return;
        }
        if !self.running {
            return;
        }
        self.progress_s += dt;
        let len = Self::clip_len(anims, &self.clip_name);
        match self.play_type {
            PlayType::Loop => {
                if len > 1e-6 {
                    self.progress_s = self.progress_s.rem_euclid(len);
                } else {
                    self.progress_s = 0.0;
                }
            }
            PlayType::PlayOnceHold => {
                if self.progress_s >= len {
                    self.progress_s = len;
                    self.running = false;
                    self.holding = true;
                }
            }
            PlayType::PlayOnceStop => {
                if self.progress_s >= len {
                    self.progress_s = len;
                    self.running = false;
                    self.stopped = true;
                }
            }
        }
    }

    fn set_progress_ratio(&mut self, ratio: f64, anims: &BedrockAnimationSet) {
        if let Some(ref mut tr) = self.transition {
            tr.to.set_progress_ratio(ratio, anims);
            return;
        }
        let len = Self::clip_len(anims, &self.clip_name);
        self.progress_s = ratio.clamp(0.0, 1.0) * len;
    }

    fn adjust_progress_s(&mut self, delta_s: f64, anims: &BedrockAnimationSet) {
        if let Some(ref mut tr) = self.transition {
            tr.to.adjust_progress_s(delta_s, anims);
            return;
        }
        let len = Self::clip_len(anims, &self.clip_name);
        self.progress_s = (self.progress_s + delta_s).clamp(0.0, len);
    }

    fn start_transition(
        &mut self,
        next: TrackRunner,
        transition_s: f64,
        anims: &BedrockAnimationSet,
    ) {
        if transition_s <= 1e-6 {
            *self = next;
            return;
        }
        let from_channels = self.sample_raw_channels(anims);
        self.running = false;
        self.transition = Some(TrackTransition {
            from_channels,
            to: Box::new(next),
            elapsed_s: 0.0,
            duration_s: transition_s,
        });
    }
}

#[derive(Debug, Clone, Copy)]
struct TrackSlot {
    blending: bool,
}

const STATIC_BASE_TRACK: usize = 0;
const STATIC_BOLT_CAUGHT_TRACK: usize = 1;
const STATIC_ADS_TRACK: usize = 2;
const STATIC_MAIN_TRACK: usize = 3;
const STATIC_TRACK_COUNT: usize = 4;

const BLEND_MOVEMENT_TRACK: usize = 0;
const BLEND_SLIDE_TRACK: usize = 1;
const BLEND_TRACK_COUNT: usize = 2;

struct AnimationTrackController {
    static_tracks: Vec<Option<TrackRunner>>,
    gun_kick_tracks: Vec<Option<TrackRunner>>,
    blending_tracks: Vec<Option<TrackRunner>>,
}

impl AnimationTrackController {
    fn new() -> Self {
        Self {
            static_tracks: vec![None; STATIC_TRACK_COUNT],
            gun_kick_tracks: Vec::new(),
            blending_tracks: vec![None; BLEND_TRACK_COUNT],
        }
    }

    fn run_static(
        &mut self,
        track: usize,
        clip: &str,
        play_type: PlayType,
        transition_s: f64,
        anims: &BedrockAnimationSet,
    ) {
        if !anims.clips.contains_key(clip) {
            return;
        }
        let next = TrackRunner::new(clip.to_owned(), play_type);
        match self.static_tracks[track].as_mut() {
            Some(cur) if transition_s > 1e-6 => cur.start_transition(next, transition_s, anims),
            _ => self.static_tracks[track] = Some(next),
        }
    }

    fn stop_static(&mut self, track: usize) {
        self.static_tracks[track] = None;
    }

    fn is_static_stopped(&self, track: usize) -> bool {
        self.static_tracks[track]
            .as_ref()
            .is_none_or(TrackRunner::is_stopped)
    }

    fn is_static_holding(&self, track: usize) -> bool {
        self.static_tracks[track]
            .as_ref()
            .is_some_and(TrackRunner::is_holding)
    }

    fn run_gun_kick(&mut self, clip: &str, anims: &BedrockAnimationSet) {
        if !anims.clips.contains_key(clip) {
            return;
        }
        let next = TrackRunner::new(clip.to_owned(), PlayType::PlayOnceStop);
        if let Some(slot) = self
            .gun_kick_tracks
            .iter_mut()
            .find(|s| s.as_ref().is_none_or(TrackRunner::is_stopped))
        {
            *slot = Some(next);
        } else {
            self.gun_kick_tracks.push(Some(next));
        }
    }

    fn run_blending(
        &mut self,
        track: usize,
        clip: &str,
        play_type: PlayType,
        transition_s: f64,
        anims: &BedrockAnimationSet,
    ) {
        if !anims.clips.contains_key(clip) {
            return;
        }
        let next = TrackRunner::new(clip.to_owned(), play_type);
        match self.blending_tracks[track].as_mut() {
            Some(cur) if transition_s > 1e-6 => cur.start_transition(next, transition_s, anims),
            _ => self.blending_tracks[track] = Some(next),
        }
    }

    fn is_blending_stopped(&self, track: usize) -> bool {
        self.blending_tracks[track]
            .as_ref()
            .is_none_or(TrackRunner::is_stopped)
    }

    fn is_blending_holding(&self, track: usize) -> bool {
        self.blending_tracks[track]
            .as_ref()
            .is_some_and(TrackRunner::is_holding)
    }

    fn advance(&mut self, dt: f64, anims: &BedrockAnimationSet) {
        for r in self.static_tracks.iter_mut().flatten() {
            r.advance(dt, anims);
        }
        for r in self.gun_kick_tracks.iter_mut().flatten() {
            r.advance(dt, anims);
        }
        for r in self.blending_tracks.iter_mut().flatten() {
            r.advance(dt, anims);
        }
    }

    fn evaluate(&self, anims: &BedrockAnimationSet) -> FxHashMap<String, BoneSample> {
        let mut acc: FxHashMap<String, BoneSample> = FxHashMap::default();
        let groups: [(&[Option<TrackRunner>], TrackSlot); 3] = [
            (&self.static_tracks, TrackSlot { blending: false }),
            (&self.gun_kick_tracks, TrackSlot { blending: true }),
            (&self.blending_tracks, TrackSlot { blending: true }),
        ];

        for (tracks, slot) in groups {
            for runner in tracks.iter().flatten() {
                if runner.is_stopped() {
                    continue;
                }
                let channels = runner.sample_raw_channels(anims);
                for (bone, snap) in channels {
                    let entry = acc.entry(bone).or_default();
                    if slot.blending {
                        if let Some(p) = snap.pos {
                            entry.pos_px[0] += p[0];
                            entry.pos_px[1] += p[1];
                            entry.pos_px[2] += p[2];
                        }
                        if let Some(q) = snap.rot {
                            entry.rot_quat = quat_mul(entry.rot_quat, q);
                        }
                        if let Some(s) = snap.scale {
                            entry.scale[0] *= s[0];
                            entry.scale[1] *= s[1];
                            entry.scale[2] *= s[2];
                        }
                    } else {
                        if let Some(p) = snap.pos {
                            entry.pos_px = p;
                        }
                        if let Some(q) = snap.rot {
                            entry.rot_quat = q;
                        }
                        if let Some(s) = snap.scale {
                            entry.scale = s;
                        }
                    }
                }
            }
        }
        acc
    }
}

/// Second-order spring filter matching TaCZ `SecondOrderDynamics`.
#[derive(Debug, Clone, Copy)]
pub struct SecondOrderDynamics {
    k1: f64,
    k2: f64,
    k3: f64,
    xp: f64,
    y: f64,
    yd: f64,
}

impl SecondOrderDynamics {
    /// Creates a second-order dynamics filter with frequency `f`, damping `z`, response `r`, and initial value `x0`.
    pub fn new(f: f64, z: f64, r: f64, x0: f64) -> Self {
        let k1 = z / (PI * f);
        let k2 = 1.0 / ((2.0 * PI * f) * (2.0 * PI * f));
        let k3 = r * z / (2.0 * PI * f);
        Self {
            k1,
            k2,
            k3,
            xp: x0,
            y: x0,
            yd: 0.0,
        }
    }

    /// Advances the filter by `dt` seconds toward target `x`.
    pub fn update(&mut self, dt: f64, x: f64) -> f64 {
        if dt <= 1e-9 {
            return self.y;
        }
        let xd = (x - self.xp) / dt;
        self.xp = x;
        let k2_stable = self
            .k2
            .max(dt * dt * 0.5 + dt * self.k1 * 0.5)
            .max(dt * self.k1);
        self.y += dt * self.yd;
        self.yd += dt * (x + self.k3 * xd - self.y - self.k1 * self.yd) / k2_stable;
        self.y
    }
}

/// Movement direction input for a scenario step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoveInput {
    #[default]
    Idle,
    Forward,
    Backward,
    Left,
    Right,
    Sprint,
}

impl MoveInput {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "idle" | "none" | "stand" | "still" => Ok(Self::Idle),
            "forward" | "walk" | "walk_forward" | "up" => Ok(Self::Forward),
            "backward" | "back" | "walk_backward" | "down" => Ok(Self::Backward),
            "left" | "strafe_left" | "side_left" => Ok(Self::Left),
            "right" | "strafe_right" | "side_right" => Ok(Self::Right),
            "sprint" | "run" => Ok(Self::Sprint),
            other => Err(format!(
                "invalid scenario move {other:?}: expected idle, forward, backward, left, right, or sprint"
            )),
        }
    }

    fn is_moving(self) -> bool {
        self != Self::Idle
    }
}

/// Discrete triggerable weapon action at the start of a scenario step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenarioAction {
    Draw,
    PutAway,
    Shoot,
    Reload,
    ReloadEmpty,
    ReloadTactical,
    Inspect,
    InspectEmpty,
    Melee,
    MeleePush,
    MeleeStock,
    MeleeBayonet,
    Bolt,
}

impl ScenarioAction {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "draw" => Ok(Self::Draw),
            "put_away" | "holster" => Ok(Self::PutAway),
            "shoot" | "fire" => Ok(Self::Shoot),
            "reload" => Ok(Self::Reload),
            "reload_empty" => Ok(Self::ReloadEmpty),
            "reload_tactical" => Ok(Self::ReloadTactical),
            "inspect" => Ok(Self::Inspect),
            "inspect_empty" => Ok(Self::InspectEmpty),
            "melee" => Ok(Self::Melee),
            "melee_push" => Ok(Self::MeleePush),
            "melee_stock" => Ok(Self::MeleeStock),
            "melee_bayonet" => Ok(Self::MeleeBayonet),
            "bolt" => Ok(Self::Bolt),
            other => Err(format!("invalid scenario action {other:?}")),
        }
    }
}

/// Single timed step in a weapon scenario timeline.
#[derive(Debug, Clone)]
pub struct ScenarioStep {
    pub label: String,
    pub duration: f64,
    pub move_input: MoveInput,
    pub crouch: bool,
    pub lie: bool,
    pub ride: bool,
    pub aim: bool,
    pub jump: bool,
    pub on_ground: Option<bool>,
    pub speed_bps: Option<f64>,
    pub action: Option<ScenarioAction>,
    pub ammo: Option<u32>,
    pub bullet_in_barrel: Option<bool>,
    pub melee_variant: Option<u8>,
}

/// Complete scenario timeline driving both TaCZ 1P default state machine and 3P PlayerAnimator layers.
#[derive(Debug, Clone)]
pub struct WeaponScenario {
    pub initial_ammo: u32,
    pub max_ammo: u32,
    pub has_bullet_in_barrel: bool,
    pub extended_mag_level: u8,
    pub gun_data: GunDataParams,
    pub skip_draw: bool,
    pub steps: Vec<ScenarioStep>,
}

impl WeaponScenario {
    /// Parses a scenario JSON file, optionally using `base_gun_data` as defaults.
    pub fn parse(bytes: &[u8], base_gun_data: Option<&GunDataParams>) -> Result<Self, String> {
        let root: Value =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid scenario json: {e}"))?;
        let obj = root
            .as_object()
            .ok_or_else(|| "scenario json root must be an object".to_owned())?;

        let mut gd = base_gun_data.cloned().unwrap_or_default();
        if let Some(v) = obj.get("max_ammo").and_then(Value::as_u64) {
            gd.ammo_amount = v as u32;
        }
        if let Some(v) = obj.get("open_bolt").and_then(Value::as_bool) {
            gd.open_bolt = v;
        }
        if let Some(v) = obj.get("can_slide").and_then(Value::as_bool) {
            gd.can_slide = v;
        }
        if let Some(v) = obj.get("draw_time").and_then(Value::as_f64) {
            gd.draw_time = v.max(0.0);
        }
        if let Some(v) = obj.get("put_away_time").and_then(Value::as_f64) {
            gd.put_away_time = v.max(0.0);
        }
        if let Some(v) = obj.get("aim_time").and_then(Value::as_f64) {
            gd.aim_time = v.max(0.01);
        }
        if let Some(v) = obj.get("iron_zoom").and_then(Value::as_f64) {
            gd.iron_zoom = v.max(1.0);
        }
        if let Some(v) = obj.get("reload_feed_empty").and_then(Value::as_f64) {
            gd.reload_feed_empty = v.max(0.0);
        }
        if let Some(v) = obj.get("reload_feed_tactical").and_then(Value::as_f64) {
            gd.reload_feed_tactical = v.max(0.0);
        }
        if let Some(v) = obj.get("move_speed_base").and_then(Value::as_f64) {
            gd.move_speed_base = v;
        }
        if let Some(v) = obj.get("move_speed_aim").and_then(Value::as_f64) {
            gd.move_speed_aim = v;
        }
        if let Some(v) = obj.get("move_speed_reload").and_then(Value::as_f64) {
            gd.move_speed_reload = v;
        }
        if let Some(v) = obj.get("rpm").and_then(Value::as_f64) {
            gd.rpm = v.max(1.0);
        }

        let max_ammo = gd.ammo_amount;
        let initial_ammo = obj
            .get("initial_ammo")
            .or_else(|| obj.get("ammo"))
            .and_then(Value::as_u64)
            .map_or(max_ammo, |v| v as u32);
        let has_bullet_in_barrel = obj
            .get("has_bullet_in_barrel")
            .or_else(|| obj.get("bullet_in_barrel"))
            .and_then(Value::as_bool)
            .unwrap_or(!gd.open_bolt && initial_ammo > 0);
        let extended_mag_level = obj
            .get("extended_mag_level")
            .and_then(Value::as_u64)
            .map_or(0, |v| (v as u8).min(3));
        let skip_draw = obj
            .get("skip_draw")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let steps_val = obj
            .get("steps")
            .and_then(Value::as_array)
            .ok_or_else(|| "scenario json missing \"steps\" array".to_owned())?;
        if steps_val.is_empty() {
            return Err("scenario \"steps\" array must not be empty".to_owned());
        }

        let mut steps = Vec::with_capacity(steps_val.len());
        for (idx, sval) in steps_val.iter().enumerate() {
            let sobj = sval
                .as_object()
                .ok_or_else(|| format!("scenario step {idx} must be an object"))?;
            let duration = sobj
                .get("duration")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| format!("scenario step {idx} requires positive \"duration\""))?;
            let move_input = match sobj.get("move").and_then(Value::as_str) {
                Some(s) => MoveInput::parse(s)?,
                None => MoveInput::Idle,
            };
            let action = match sobj.get("action").and_then(Value::as_str) {
                Some(s) if !s.trim().is_empty() => Some(ScenarioAction::parse(s)?),
                _ => None,
            };
            let crouch = sobj
                .get("crouch")
                .or_else(|| sobj.get("sneak"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let lie = sobj
                .get("lie")
                .or_else(|| sobj.get("prone"))
                .or_else(|| sobj.get("crawl"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let ride = sobj.get("ride").and_then(Value::as_bool).unwrap_or(false);
            let aim = sobj.get("aim").and_then(Value::as_bool).unwrap_or(false);
            let jump = sobj.get("jump").and_then(Value::as_bool).unwrap_or(false);
            let on_ground = sobj.get("on_ground").and_then(Value::as_bool);
            let speed_bps = sobj
                .get("speed")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0);
            let ammo = sobj.get("ammo").and_then(Value::as_u64).map(|v| v as u32);
            let bullet_in_barrel = sobj
                .get("bullet_in_barrel")
                .or_else(|| sobj.get("has_bullet_in_barrel"))
                .and_then(Value::as_bool);
            let melee_variant = sobj
                .get("melee_variant")
                .and_then(Value::as_u64)
                .map(|v| (v as u8).clamp(1, 3));
            let label = sobj
                .get("label")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("step_{}", idx + 1));

            steps.push(ScenarioStep {
                label,
                duration,
                move_input,
                crouch,
                lie,
                ride,
                aim,
                jump,
                on_ground,
                speed_bps,
                action,
                ammo,
                bullet_in_barrel,
                melee_variant,
            });
        }

        Ok(Self {
            initial_ammo,
            max_ammo,
            has_bullet_in_barrel,
            extended_mag_level,
            gun_data: gd,
            skip_draw,
            steps,
        })
    }

    /// Total scenario duration in seconds.
    pub fn total_duration(&self) -> f64 {
        self.steps.iter().map(|s| s.duration).sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoveState {
    Idle,
    Walk { mode: i8 },
    Run { mode: i8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MainState {
    Start,
    Idle,
    Inspect,
    Final,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoltCaughtState {
    Normal,
    BoltCaught,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlideState {
    Normal,
    Slide,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdsState {
    Normal,
    Aiming,
}

struct FirstPersonStateMachine {
    ctrl: AnimationTrackController,
    main_state: MainState,
    bolt_caught: BoltCaughtState,
    move_state: MoveState,
    slide_state: SlideState,
    ads_state: AdsState,
    ads_last_progress: f64,
    aim_progress: f64,
    aim_dynamics: SecondOrderDynamics,
    jump_dynamics: SecondOrderDynamics,
    jump_sway_progress: f64,
    last_on_ground: bool,
    walk_dist: f64,
    walk_dist_anchor: f64,
    shoot_cooldown_s: f64,
    bayonet_counter: u8,
    gun_state: GunState,
    gun_data: GunDataParams,
    max_ammo: u32,
    pending_reload_feed_s: Option<(f64, bool)>,
}

impl FirstPersonStateMachine {
    fn new(
        gun_state: GunState,
        gun_data: GunDataParams,
        max_ammo: u32,
        skip_draw: bool,
        anims: &BedrockAnimationSet,
    ) -> Self {
        let mut ctrl = AnimationTrackController::new();
        ctrl.run_static(STATIC_BASE_TRACK, "static_idle", PlayType::Loop, 0.0, anims);
        let bolt_caught = if gun_state.is_no_ammo() {
            ctrl.run_static(
                STATIC_BOLT_CAUGHT_TRACK,
                "static_bolt_caught",
                PlayType::Loop,
                0.0,
                anims,
            );
            BoltCaughtState::BoltCaught
        } else {
            BoltCaughtState::Normal
        };
        let main_state = if skip_draw {
            MainState::Idle
        } else {
            MainState::Start
        };
        Self {
            ctrl,
            main_state,
            bolt_caught,
            move_state: MoveState::Idle,
            slide_state: SlideState::Normal,
            ads_state: AdsState::Normal,
            ads_last_progress: 0.0,
            aim_progress: 0.0,
            aim_dynamics: SecondOrderDynamics::new(1.2, 1.2, 0.5, 0.0),
            jump_dynamics: SecondOrderDynamics::new(0.28, 1.0, 0.65, 0.0),
            jump_sway_progress: 0.0,
            last_on_ground: true,
            walk_dist: 0.0,
            walk_dist_anchor: 0.0,
            shoot_cooldown_s: 0.0,
            bayonet_counter: 0,
            gun_state,
            gun_data,
            max_ammo,
            pending_reload_feed_s: None,
        }
    }

    fn is_reloading(&self) -> bool {
        self.pending_reload_feed_s.is_some()
    }

    fn trigger_action(&mut self, action: ScenarioAction, anims: &BedrockAnimationSet) {
        match action {
            ScenarioAction::Draw => {
                self.ctrl.run_static(
                    STATIC_MAIN_TRACK,
                    "draw",
                    PlayType::PlayOnceStop,
                    0.0,
                    anims,
                );
                self.main_state = MainState::Idle;
            }
            ScenarioAction::PutAway => {
                let put_away_time = self.gun_data.put_away_time;
                self.ctrl.run_static(
                    STATIC_MAIN_TRACK,
                    "put_away",
                    PlayType::PlayOnceHold,
                    put_away_time * 0.75,
                    anims,
                );
                if let Some(r) = self.ctrl.static_tracks[STATIC_MAIN_TRACK].as_mut() {
                    r.set_progress_ratio(1.0, anims);
                    r.adjust_progress_s(-put_away_time, anims);
                }
                self.main_state = MainState::Final;
            }
            ScenarioAction::Shoot => {
                if self.main_state == MainState::Inspect {
                    self.ctrl.stop_static(STATIC_MAIN_TRACK);
                    self.main_state = MainState::Idle;
                }
                self.ctrl.run_gun_kick("shoot", anims);
                self.shoot_cooldown_s = self.gun_data.shoot_interval_s();
                if self.gun_data.open_bolt {
                    self.gun_state.ammo = self.gun_state.ammo.saturating_sub(1);
                } else if self.gun_state.has_bullet_in_barrel {
                    if self.gun_state.ammo > 0 {
                        self.gun_state.ammo -= 1;
                    } else {
                        self.gun_state.has_bullet_in_barrel = false;
                    }
                } else {
                    self.gun_state.ammo = self.gun_state.ammo.saturating_sub(1);
                }
            }
            ScenarioAction::Reload => {
                let empty = self.gun_state.is_no_ammo();
                self.start_reload(empty, anims);
            }
            ScenarioAction::ReloadEmpty => {
                self.gun_state.ammo = 0;
                self.gun_state.has_bullet_in_barrel = false;
                self.start_reload(true, anims);
            }
            ScenarioAction::ReloadTactical => {
                self.start_reload(false, anims);
            }
            ScenarioAction::Inspect => {
                if self.aim_progress < 1.0 {
                    let clip = if self.gun_state.is_no_ammo() {
                        "inspect_empty"
                    } else {
                        "inspect"
                    };
                    self.ctrl.run_static(
                        STATIC_MAIN_TRACK,
                        clip,
                        PlayType::PlayOnceStop,
                        0.2,
                        anims,
                    );
                    self.main_state = MainState::Inspect;
                }
            }
            ScenarioAction::InspectEmpty => {
                self.gun_state.ammo = 0;
                self.gun_state.has_bullet_in_barrel = false;
                if self.aim_progress < 1.0 {
                    self.ctrl.run_static(
                        STATIC_MAIN_TRACK,
                        "inspect_empty",
                        PlayType::PlayOnceStop,
                        0.2,
                        anims,
                    );
                    self.main_state = MainState::Inspect;
                }
            }
            ScenarioAction::Melee | ScenarioAction::MeleePush => {
                let clip = if anims.clips.contains_key("melee_push") {
                    "melee_push"
                } else {
                    "melee_stock"
                };
                self.ctrl
                    .run_static(STATIC_MAIN_TRACK, clip, PlayType::PlayOnceStop, 0.2, anims);
                self.main_state = MainState::Idle;
            }
            ScenarioAction::MeleeStock => {
                self.ctrl.run_static(
                    STATIC_MAIN_TRACK,
                    "melee_stock",
                    PlayType::PlayOnceStop,
                    0.2,
                    anims,
                );
                self.main_state = MainState::Idle;
            }
            ScenarioAction::MeleeBayonet => {
                let clip = format!("melee_bayonet_{}", self.bayonet_counter + 1);
                self.bayonet_counter = (self.bayonet_counter + 1) % 3;
                self.ctrl
                    .run_static(STATIC_MAIN_TRACK, &clip, PlayType::PlayOnceStop, 0.2, anims);
                self.main_state = MainState::Idle;
            }
            ScenarioAction::Bolt => {
                self.ctrl.run_static(
                    STATIC_MAIN_TRACK,
                    "bolt",
                    PlayType::PlayOnceStop,
                    0.2,
                    anims,
                );
                self.main_state = MainState::Idle;
            }
        }
    }

    fn start_reload(&mut self, empty: bool, anims: &BedrockAnimationSet) {
        let clip = if empty {
            "reload_empty"
        } else if anims.clips.contains_key("reload_tactical") {
            "reload_tactical"
        } else {
            "reload_empty"
        };
        self.ctrl
            .run_static(STATIC_MAIN_TRACK, clip, PlayType::PlayOnceStop, 0.2, anims);
        let feed_s = if empty {
            self.gun_data.reload_feed_empty
        } else {
            self.gun_data.reload_feed_tactical
        };
        self.pending_reload_feed_s = Some((feed_s, empty));
        self.main_state = MainState::Idle;
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        dt: f64,
        move_input: MoveInput,
        crouch: bool,
        lie: bool,
        aim: bool,
        on_ground: bool,
        vertical_vel: f64,
        speed_bps: f64,
        anims: &BedrockAnimationSet,
    ) -> (FxHashMap<String, BoneSample>, f64) {
        if let Some((rem, empty)) = self.pending_reload_feed_s {
            let next_rem = rem - dt;
            if next_rem <= 0.0 {
                self.gun_state.ammo = self.max_ammo;
                if !self.gun_data.open_bolt {
                    self.gun_state.has_bullet_in_barrel = true;
                }
                if empty && !self.gun_data.open_bolt && self.max_ammo > 0 {
                    self.gun_state.has_bullet_in_barrel = true;
                }
                self.pending_reload_feed_s = None;
            } else {
                self.pending_reload_feed_s = Some((next_rem, empty));
            }
        }

        if self.shoot_cooldown_s > 0.0 {
            self.shoot_cooldown_s = (self.shoot_cooldown_s - dt).max(0.0);
        }

        if move_input.is_moving() && on_ground {
            self.walk_dist += speed_bps * dt * WALK_DIST_PER_BLOCK;
        }

        let main_stopped = self.ctrl.is_static_stopped(STATIC_MAIN_TRACK);
        let aim_allowed = aim && main_stopped && move_input != MoveInput::Sprint;
        let aim_delta = dt / self.gun_data.aim_time.max(0.01);
        if aim_allowed {
            self.aim_progress = (self.aim_progress + aim_delta).min(1.0);
        } else {
            self.aim_progress = (self.aim_progress - aim_delta).max(0.0);
        }
        let smooth_aim = self
            .aim_dynamics
            .update(dt, self.aim_progress)
            .clamp(0.0, 1.0);

        match self.bolt_caught {
            BoltCaughtState::Normal => {
                if self.gun_state.is_no_ammo() {
                    self.bolt_caught = BoltCaughtState::BoltCaught;
                    self.ctrl.run_static(
                        STATIC_BOLT_CAUGHT_TRACK,
                        "static_bolt_caught",
                        PlayType::Loop,
                        0.0,
                        anims,
                    );
                }
            }
            BoltCaughtState::BoltCaught => {
                if !self.gun_state.is_no_ammo() {
                    self.bolt_caught = BoltCaughtState::Normal;
                    self.ctrl.stop_static(STATIC_BOLT_CAUGHT_TRACK);
                }
            }
        }

        if self.main_state == MainState::Inspect {
            if self.ctrl.is_static_stopped(STATIC_MAIN_TRACK) {
                self.main_state = MainState::Idle;
            } else if self.aim_progress > 0.0 {
                self.ctrl.stop_static(STATIC_MAIN_TRACK);
                self.main_state = MainState::Idle;
            }
        }

        self.update_ads(anims);
        self.update_movement(move_input, on_ground, anims);
        self.update_slide(crouch && !lie, aim_allowed, anims);

        self.ctrl.advance(dt, anims);

        let jump_offset_y = self.update_jump_sway(dt, on_ground, vertical_vel);
        let mut samples = self.ctrl.evaluate(anims);
        if jump_offset_y.abs() > 1e-6 {
            let root = samples.entry("root".to_owned()).or_default();
            root.pos_px[1] += jump_offset_y;
        }
        (samples, smooth_aim)
    }

    fn update_ads(&mut self, anims: &BedrockAnimationSet) {
        let main_stopped = self.ctrl.is_static_stopped(STATIC_MAIN_TRACK);
        match self.ads_state {
            AdsState::Normal => {
                if (self.aim_progress > self.ads_last_progress || self.aim_progress >= 1.0)
                    && main_stopped
                {
                    self.ads_state = AdsState::Aiming;
                    let clip = if anims.clips.contains_key("aim_start") {
                        "aim_start"
                    } else {
                        "ADS_up"
                    };
                    self.ctrl.run_static(
                        STATIC_ADS_TRACK,
                        clip,
                        PlayType::PlayOnceHold,
                        0.2,
                        anims,
                    );
                    if self.main_state == MainState::Inspect {
                        self.ctrl.stop_static(STATIC_MAIN_TRACK);
                        self.main_state = MainState::Idle;
                    }
                } else {
                    self.ads_last_progress = self.aim_progress;
                }
            }
            AdsState::Aiming => {
                if self.ctrl.is_static_holding(STATIC_ADS_TRACK) && anims.clips.contains_key("aim")
                {
                    self.ctrl.run_static(
                        STATIC_ADS_TRACK,
                        "aim",
                        PlayType::PlayOnceHold,
                        0.2,
                        anims,
                    );
                }
                if self.aim_progress < self.ads_last_progress || !main_stopped {
                    self.ads_state = AdsState::Normal;
                    let clip = if anims.clips.contains_key("aim_end") {
                        "aim_end"
                    } else {
                        "ADS_down"
                    };
                    self.ctrl.run_static(
                        STATIC_ADS_TRACK,
                        clip,
                        PlayType::PlayOnceStop,
                        0.2,
                        anims,
                    );
                    if let Some(r) = self.ctrl.static_tracks[STATIC_ADS_TRACK].as_mut() {
                        r.set_progress_ratio(1.0 - self.aim_progress, anims);
                    }
                } else {
                    self.ads_last_progress = self.aim_progress;
                }
            }
        }
    }

    fn update_movement(
        &mut self,
        move_input: MoveInput,
        on_ground: bool,
        anims: &BedrockAnimationSet,
    ) {
        let main_stopped = self.ctrl.is_static_stopped(STATIC_MAIN_TRACK);
        let want_run = move_input == MoveInput::Sprint && main_stopped;
        let want_walk = move_input.is_moving() && !want_run;

        match self.move_state {
            MoveState::Idle => {
                if want_run {
                    self.enter_run(anims);
                } else if want_walk {
                    self.move_state = MoveState::Walk { mode: -1 };
                }
            }
            MoveState::Run { .. } => {
                if !move_input.is_moving() {
                    self.exit_run(anims);
                    self.move_state = MoveState::Idle;
                } else if !want_run {
                    self.exit_run(anims);
                    self.move_state = MoveState::Walk { mode: -1 };
                }
            }
            MoveState::Walk { .. } => {
                if !move_input.is_moving() {
                    self.ctrl.run_blending(
                        BLEND_MOVEMENT_TRACK,
                        "idle",
                        PlayType::PlayOnceHold,
                        0.4,
                        anims,
                    );
                    self.move_state = MoveState::Idle;
                } else if want_run {
                    self.ctrl.run_blending(
                        BLEND_MOVEMENT_TRACK,
                        "idle",
                        PlayType::PlayOnceHold,
                        0.4,
                        anims,
                    );
                    self.enter_run(anims);
                }
            }
        }

        match self.move_state {
            MoveState::Idle => {
                if self.ctrl.is_blending_stopped(BLEND_MOVEMENT_TRACK)
                    || self.ctrl.is_blending_holding(BLEND_MOVEMENT_TRACK)
                {
                    self.ctrl.run_blending(
                        BLEND_MOVEMENT_TRACK,
                        "idle",
                        PlayType::Loop,
                        0.0,
                        anims,
                    );
                }
            }
            MoveState::Run { mut mode } => {
                if self.ctrl.is_blending_holding(BLEND_MOVEMENT_TRACK) {
                    self.ctrl
                        .run_blending(BLEND_MOVEMENT_TRACK, "run", PlayType::Loop, 0.2, anims);
                    mode = 0;
                    self.walk_dist_anchor = self.walk_dist;
                }
                if mode != -1 {
                    if !on_ground {
                        if mode != 1 {
                            mode = 1;
                            self.ctrl.run_blending(
                                BLEND_MOVEMENT_TRACK,
                                "run_hold",
                                PlayType::Loop,
                                0.6,
                                anims,
                            );
                        }
                    } else {
                        if mode != 0 {
                            mode = 0;
                            self.ctrl.run_blending(
                                BLEND_MOVEMENT_TRACK,
                                "run",
                                PlayType::Loop,
                                0.2,
                                anims,
                            );
                        }
                        let ratio =
                            ((self.walk_dist - self.walk_dist_anchor).rem_euclid(2.0)) * 0.5;
                        if let Some(r) = self.ctrl.blending_tracks[BLEND_MOVEMENT_TRACK].as_mut() {
                            r.set_progress_ratio(ratio, anims);
                        }
                    }
                }
                self.move_state = MoveState::Run { mode };
            }
            MoveState::Walk { mut mode } => {
                if self.shoot_cooldown_s > 0.0 {
                    if mode != 0 {
                        mode = 0;
                        self.ctrl.run_blending(
                            BLEND_MOVEMENT_TRACK,
                            "idle",
                            PlayType::Loop,
                            0.3,
                            anims,
                        );
                    }
                } else if !on_ground {
                    if mode != 0 {
                        mode = 0;
                        self.ctrl.run_blending(
                            BLEND_MOVEMENT_TRACK,
                            "idle",
                            PlayType::Loop,
                            0.6,
                            anims,
                        );
                    }
                } else if self.aim_progress > 0.5 {
                    if mode != 1 {
                        mode = 1;
                        self.ctrl.run_blending(
                            BLEND_MOVEMENT_TRACK,
                            "walk_aiming",
                            PlayType::Loop,
                            0.3,
                            anims,
                        );
                    }
                } else if move_input == MoveInput::Forward || move_input == MoveInput::Sprint {
                    if mode != 2 {
                        mode = 2;
                        self.ctrl.run_blending(
                            BLEND_MOVEMENT_TRACK,
                            "walk_forward",
                            PlayType::Loop,
                            0.4,
                            anims,
                        );
                        self.walk_dist_anchor = self.walk_dist;
                    }
                } else if move_input == MoveInput::Backward {
                    if mode != 3 {
                        mode = 3;
                        self.ctrl.run_blending(
                            BLEND_MOVEMENT_TRACK,
                            "walk_backward",
                            PlayType::Loop,
                            0.4,
                            anims,
                        );
                        self.walk_dist_anchor = self.walk_dist;
                    }
                } else if matches!(move_input, MoveInput::Left | MoveInput::Right) && mode != 4 {
                    mode = 4;
                    self.ctrl.run_blending(
                        BLEND_MOVEMENT_TRACK,
                        "walk_sideway",
                        PlayType::Loop,
                        0.4,
                        anims,
                    );
                    self.walk_dist_anchor = self.walk_dist;
                }
                if (1..=4).contains(&mode) {
                    let ratio = ((self.walk_dist - self.walk_dist_anchor).rem_euclid(2.0)) * 0.5;
                    if let Some(r) = self.ctrl.blending_tracks[BLEND_MOVEMENT_TRACK].as_mut() {
                        r.set_progress_ratio(ratio, anims);
                    }
                }
                self.move_state = MoveState::Walk { mode };
            }
        }
    }

    fn enter_run(&mut self, anims: &BedrockAnimationSet) {
        self.move_state = MoveState::Run { mode: -1 };
        self.ctrl.run_blending(
            BLEND_MOVEMENT_TRACK,
            "run_start",
            PlayType::PlayOnceHold,
            0.2,
            anims,
        );
    }

    fn exit_run(&mut self, anims: &BedrockAnimationSet) {
        self.ctrl.run_blending(
            BLEND_MOVEMENT_TRACK,
            "run_end",
            PlayType::PlayOnceHold,
            0.3,
            anims,
        );
    }

    fn update_slide(&mut self, crouching: bool, is_aiming: bool, anims: &BedrockAnimationSet) {
        let should_slide = crouching && self.gun_data.can_slide;
        let main_stopped = self.ctrl.is_static_stopped(STATIC_MAIN_TRACK);
        match self.slide_state {
            SlideState::Normal => {
                if should_slide && main_stopped && !is_aiming {
                    self.slide_state = SlideState::Slide;
                    self.ctrl.run_blending(
                        BLEND_SLIDE_TRACK,
                        "slide",
                        PlayType::PlayOnceHold,
                        0.5,
                        anims,
                    );
                }
            }
            SlideState::Slide => {
                if !should_slide || !main_stopped || is_aiming {
                    self.slide_state = SlideState::Normal;
                    self.ctrl.run_blending(
                        BLEND_SLIDE_TRACK,
                        "slide_back",
                        PlayType::PlayOnceHold,
                        0.2,
                        anims,
                    );
                } else if self.ctrl.is_static_stopped(STATIC_BASE_TRACK)
                    || self.ctrl.is_blending_holding(BLEND_SLIDE_TRACK)
                {
                    self.ctrl.run_blending(
                        BLEND_SLIDE_TRACK,
                        "slide_idle",
                        PlayType::Loop,
                        0.4,
                        anims,
                    );
                }
            }
        }
    }

    fn update_jump_sway(&mut self, dt: f64, on_ground: bool, vertical_vel: f64) -> f64 {
        if on_ground {
            if !self.last_on_ground {
                self.jump_sway_progress = (vertical_vel / -0.1).min(1.0);
                self.last_on_ground = true;
            } else {
                self.jump_sway_progress = (self.jump_sway_progress - dt / 0.15).max(0.0);
            }
        } else if self.last_on_ground {
            self.jump_sway_progress = (vertical_vel / 0.42).min(1.0);
            self.last_on_ground = false;
        } else {
            self.jump_sway_progress = (self.jump_sway_progress - dt / 0.30).max(0.0);
        }
        self.jump_dynamics
            .update(dt, -2.0 * self.jump_sway_progress)
    }
}

#[derive(Debug, Clone)]
struct ActivePlayerClip {
    name: String,
    time_s: f64,
    looped: bool,
}

#[derive(Debug, Clone, Default)]
struct PlayerAnimLayer {
    active: Option<ActivePlayerClip>,
    fade_from: Option<PlayerAnimFrame>,
    fade_elapsed_s: f64,
    fade_duration_s: f64,
}

impl PlayerAnimLayer {
    fn set_loop(&mut self, name: Option<&str>, anims: &PlayerAnimationSet) {
        let current_name = self.active.as_ref().map(|a| a.name.as_str());
        if current_name == name {
            return;
        }
        let snapshot = if self.active.is_some() {
            self.sample_frame(anims)
        } else {
            PlayerAnimFrame::default()
        };
        self.fade_from = Some(snapshot);
        self.fade_elapsed_s = 0.0;
        self.fade_duration_s = PLAYER_ANIM_FADE_S;
        self.active = name
            .filter(|n| anims.clips.contains_key(*n))
            .map(|n| ActivePlayerClip {
                name: n.to_owned(),
                time_s: 0.0,
                looped: true,
            });
    }

    fn play_once(&mut self, name: &str, anims: &PlayerAnimationSet) {
        if !anims.clips.contains_key(name) {
            return;
        }
        let snapshot = if self.active.is_some() {
            self.sample_frame(anims)
        } else {
            PlayerAnimFrame::default()
        };
        self.fade_from = Some(snapshot);
        self.fade_elapsed_s = 0.0;
        self.fade_duration_s = PLAYER_ANIM_FADE_S;
        self.active = Some(ActivePlayerClip {
            name: name.to_owned(),
            time_s: 0.0,
            looped: false,
        });
    }

    fn advance(&mut self, dt: f64, anims: &PlayerAnimationSet) {
        if self.fade_from.is_some() {
            self.fade_elapsed_s += dt;
            if self.fade_elapsed_s >= self.fade_duration_s {
                self.fade_from = None;
            }
        }
        let mut finished = false;
        if let Some(ref mut act) = self.active {
            act.time_s += dt;
            if let Some(clip) = anims.clips.get(&act.name) {
                if !act.looped && act.time_s >= clip.length {
                    finished = true;
                }
            } else {
                finished = true;
            }
        }
        if finished {
            let snapshot = self.sample_frame(anims);
            self.fade_from = Some(snapshot);
            self.fade_elapsed_s = 0.0;
            self.fade_duration_s = PLAYER_ANIM_FADE_S;
            self.active = None;
        }
    }

    fn sample_raw_clip(clip: &PlayerClip, time_s: f64) -> PlayerAnimFrame {
        let mut out = PlayerAnimFrame::default();
        let t = sample_player_clip_time(clip, time_s);
        for bone in [
            "body", "head", "torso", "rightArm", "leftArm", "rightLeg", "leftLeg",
        ] {
            if let Some(anim) = clip.bones.get(bone) {
                let sample = PlayerBoneSample {
                    pos_px: anim
                        .position
                        .as_ref()
                        .map_or([0.0, 0.0, 0.0], |ch| ch.sample(t, [0.0, 0.0, 0.0])),
                    rot_deg: anim
                        .rotation
                        .as_ref()
                        .map_or([0.0, 0.0, 0.0], |ch| ch.sample(t, [0.0, 0.0, 0.0])),
                    scale: anim
                        .scale
                        .as_ref()
                        .map_or([1.0, 1.0, 1.0], |ch| ch.sample(t, [1.0, 1.0, 1.0])),
                    active: true,
                };
                if let Some(dst) = out.get_mut(bone) {
                    *dst = sample;
                }
            }
        }
        out
    }

    fn sample_frame(&self, anims: &PlayerAnimationSet) -> PlayerAnimFrame {
        let to_frame = self
            .active
            .as_ref()
            .and_then(|act| {
                anims
                    .clips
                    .get(&act.name)
                    .map(|c| Self::sample_raw_clip(c, act.time_s))
            })
            .unwrap_or_default();

        let Some(ref from_frame) = self.fade_from else {
            return to_frame;
        };
        let u = ease_in_out_sine(
            (self.fade_elapsed_s / self.fade_duration_s.max(1e-6)).clamp(0.0, 1.0),
        );
        blend_player_frames(from_frame, &to_frame, u)
    }

    fn apply_onto(&self, dst: &mut PlayerAnimFrame, anims: &PlayerAnimationSet) {
        let to_frame = self
            .active
            .as_ref()
            .and_then(|act| {
                anims
                    .clips
                    .get(&act.name)
                    .map(|c| Self::sample_raw_clip(c, act.time_s))
            })
            .unwrap_or_default();

        let u = if self.fade_from.is_some() {
            ease_in_out_sine(
                (self.fade_elapsed_s / self.fade_duration_s.max(1e-6)).clamp(0.0, 1.0),
            )
        } else {
            1.0
        };

        for bone in [
            "body", "head", "torso", "rightArm", "leftArm", "rightLeg", "leftLeg",
        ] {
            let to_bone = to_frame.get(bone).copied().unwrap_or_default();
            let Some(target) = dst.get_mut(bone) else {
                continue;
            };
            let Some(ref from_frame) = self.fade_from else {
                if to_bone.active {
                    *target = to_bone;
                }
                continue;
            };
            let from_bone = from_frame.get(bone).copied().unwrap_or_default();
            if !from_bone.active && !to_bone.active {
                continue;
            }
            let a = if from_bone.active {
                from_bone
            } else if target.active {
                *target
            } else {
                PlayerBoneSample::default()
            };
            let b = if to_bone.active {
                to_bone
            } else if target.active {
                *target
            } else {
                PlayerBoneSample::default()
            };
            target.pos_px = lerp3(a.pos_px, b.pos_px, u);
            target.rot_deg = lerp_rot_deg(a.rot_deg, b.rot_deg, u);
            target.scale = lerp3(a.scale, b.scale, u);
            target.active = true;
        }
    }
}

struct ThirdPersonStateMachine {
    lower: PlayerAnimLayer,
    loop_upper: PlayerAnimLayer,
    once_upper: PlayerAnimLayer,
    melee_counter: u8,
    last_stance: Option<VanillaStance>,
}

impl ThirdPersonStateMachine {
    fn new() -> Self {
        Self {
            lower: PlayerAnimLayer::default(),
            loop_upper: PlayerAnimLayer::default(),
            once_upper: PlayerAnimLayer::default(),
            melee_counter: 0,
            last_stance: None,
        }
    }

    fn trigger_action(
        &mut self,
        action: ScenarioAction,
        lie: bool,
        aiming: bool,
        melee_variant: Option<u8>,
        anims: &PlayerAnimationSet,
    ) {
        match action {
            ScenarioAction::Reload
            | ScenarioAction::ReloadEmpty
            | ScenarioAction::ReloadTactical => {
                let clip = if lie { "lie_reload" } else { "reload_upper" };
                self.once_upper.play_once(clip, anims);
            }
            ScenarioAction::Shoot => {
                let clip = match (lie, aiming) {
                    (true, false) => "lie_normal_fire",
                    (true, true) => "lie_aim_fire",
                    (false, false) => "normal_fire_upper",
                    (false, true) => "aim_fire_upper",
                };
                self.once_upper.play_once(clip, anims);
            }
            ScenarioAction::Melee
            | ScenarioAction::MeleePush
            | ScenarioAction::MeleeStock
            | ScenarioAction::MeleeBayonet => {
                let variant = melee_variant.unwrap_or_else(|| {
                    let v = (self.melee_counter % 3) + 1;
                    self.melee_counter = (self.melee_counter + 1) % 3;
                    v
                });
                let clip = match variant {
                    1 => "melee_upper",
                    2 => "melee_2_upper",
                    _ => "melee_3_upper",
                };
                self.once_upper.play_once(clip, anims);
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        dt: f64,
        move_input: MoveInput,
        crouch: bool,
        lie: bool,
        ride: bool,
        aim_progress: f64,
        on_ground: bool,
        anims: &PlayerAnimationSet,
    ) -> (PlayerPose, VanillaStance) {
        let stance = if lie {
            VanillaStance::Prone
        } else if ride {
            VanillaStance::Riding
        } else if crouch {
            VanillaStance::Crouching
        } else {
            VanillaStance::Standing
        };
        let first_tick = self.last_stance.is_none();
        let prone_changed = self
            .last_stance
            .is_some_and(|prev| (prev == VanillaStance::Prone) != (stance == VanillaStance::Prone));
        self.last_stance = Some(stance);

        let sprinting = move_input == MoveInput::Sprint;
        let moving = move_input.is_moving();

        let lower_clip = if lie {
            None
        } else if ride {
            Some("ride_lower")
        } else if !on_ground {
            Some("hold_lower")
        } else if sprinting {
            Some(if crouch {
                "crouch_walk_lower"
            } else {
                "run_lower"
            })
        } else if moving {
            Some(if crouch {
                "crouch_walk_lower"
            } else {
                "walk_lower"
            })
        } else if crouch {
            Some("crouch_lower")
        } else {
            Some("hold_lower")
        };
        self.lower.set_loop(lower_clip, anims);

        let upper_clip = if aim_progress <= 0.0 {
            if sprinting {
                if lie {
                    "lie_move"
                } else if crouch {
                    "crouch_walk_upper"
                } else {
                    "run_upper"
                }
            } else if moving {
                if lie {
                    "lie_move"
                } else if crouch {
                    "crouch_walk_upper"
                } else {
                    "walk_upper"
                }
            } else if lie {
                "lie"
            } else {
                "hold_upper"
            }
        } else if lie {
            if moving { "lie_move" } else { "lie_aim" }
        } else {
            "aim_upper"
        };
        self.loop_upper.set_loop(Some(upper_clip), anims);

        if first_tick || prone_changed {
            self.lower.fade_from = None;
            self.loop_upper.fade_from = None;
            self.once_upper.fade_from = None;
        }

        self.lower.advance(dt, anims);
        self.loop_upper.advance(dt, anims);
        self.once_upper.advance(dt, anims);

        let mut frame = PlayerAnimFrame::default();
        self.lower.apply_onto(&mut frame, anims);
        self.loop_upper.apply_onto(&mut frame, anims);
        self.once_upper.apply_onto(&mut frame, anims);

        (evaluate_player_pose_from_frame(stance, &frame), stance)
    }
}

/// Pre-simulated weapon and player state for a single timestamp in a scenario.
#[derive(Debug, Clone)]
pub struct ScenarioFrame {
    pub time_s: f64,
    pub step_index: usize,
    pub step_label: String,
    pub fp_samples: FxHashMap<String, BoneSample>,
    pub gun_state: GunState,
    pub aim_blend: f64,
    pub iron_zoom: f64,
    pub player_pose: PlayerPose,
    pub stance: VanillaStance,
}

/// Representative step marker inside a simulated scenario timeline.
#[derive(Debug, Clone)]
pub struct ScenarioStepSpan {
    pub label: String,
    pub start_s: f64,
    pub end_s: f64,
}

/// Pre-simulated 120 Hz timeline safe for parallel frame rasterization.
#[derive(Debug, Clone)]
pub struct ScenarioTimeline {
    pub duration: f64,
    pub sample_dt: f64,
    pub frames: Vec<ScenarioFrame>,
    pub steps: Vec<ScenarioStepSpan>,
}

impl ScenarioTimeline {
    /// Simulates a `WeaponScenario` across its full duration for both 1P and 3P animations.
    pub fn simulate(
        scenario: &WeaponScenario,
        base_gun_state: GunState,
        fp_anims: &BedrockAnimationSet,
        tp_anims: Option<&PlayerAnimationSet>,
    ) -> Self {
        let mut init_state = base_gun_state;
        init_state.ammo = scenario.initial_ammo;
        init_state.has_bullet_in_barrel = scenario.has_bullet_in_barrel;
        init_state.extended_mag_level = scenario.extended_mag_level;

        let mut fp = FirstPersonStateMachine::new(
            init_state,
            scenario.gun_data.clone(),
            scenario.max_ammo,
            scenario.skip_draw,
            fp_anims,
        );
        let empty_tp = PlayerAnimationSet::default();
        let tp_set = tp_anims.unwrap_or(&empty_tp);
        let mut tp = ThirdPersonStateMachine::new();

        let total_dur = scenario.total_duration();
        let total_samples = ((total_dur * SIM_HZ).ceil() as usize).max(1) + 1;
        let mut frames = Vec::with_capacity(total_samples);
        let mut step_spans = Vec::with_capacity(scenario.steps.len());

        let mut cur_t = 0.0f64;
        for (step_idx, step) in scenario.steps.iter().enumerate() {
            let start_s = cur_t;
            let end_s = cur_t + step.duration;
            step_spans.push(ScenarioStepSpan {
                label: step.label.clone(),
                start_s,
                end_s,
            });

            if let Some(a) = step.ammo {
                fp.gun_state.ammo = a;
            }
            if let Some(bib) = step.bullet_in_barrel {
                fp.gun_state.has_bullet_in_barrel = bib;
            }
            if let Some(action) = step.action {
                fp.trigger_action(action, fp_anims);
                tp.trigger_action(
                    action,
                    step.lie,
                    step.aim || fp.aim_progress > 0.0,
                    step.melee_variant,
                    tp_set,
                );
            }

            let n_ticks = ((step.duration * SIM_HZ).round() as usize).max(1);
            let tick_dt = step.duration / n_ticks as f64;
            for k in 0..n_ticks {
                let local_t = k as f64 * tick_dt;
                let (on_ground, vert_vel) = if let Some(og) = step.on_ground {
                    (og, 0.0)
                } else if step.jump {
                    if local_t < 0.02 {
                        (true, 0.0)
                    } else if local_t < 0.56 {
                        let air_t = local_t - 0.02;
                        let vy = 0.42 - 1.56 * air_t;
                        (false, vy)
                    } else {
                        (true, -0.35)
                    }
                } else {
                    (true, 0.0)
                };

                let speed_bps = step.speed_bps.unwrap_or_else(|| {
                    compute_move_speed_bps(
                        step.move_input,
                        step.crouch,
                        step.lie,
                        step.aim,
                        fp.is_reloading(),
                        &scenario.gun_data,
                    )
                });

                let dt = if frames.is_empty() && k == 0 {
                    0.0
                } else {
                    tick_dt
                };
                let (fp_samples, aim_blend) = fp.step(
                    dt,
                    step.move_input,
                    step.crouch,
                    step.lie,
                    step.aim,
                    on_ground,
                    vert_vel,
                    speed_bps,
                    fp_anims,
                );
                let (player_pose, stance) = tp.step(
                    dt,
                    step.move_input,
                    step.crouch,
                    step.lie,
                    step.ride,
                    fp.aim_progress,
                    on_ground,
                    tp_set,
                );

                frames.push(ScenarioFrame {
                    time_s: start_s + local_t,
                    step_index: step_idx,
                    step_label: step.label.clone(),
                    fp_samples,
                    gun_state: fp.gun_state,
                    aim_blend,
                    iron_zoom: scenario.gun_data.iron_zoom,
                    player_pose,
                    stance,
                });
            }
            cur_t = end_s;
        }

        Self {
            duration: total_dur,
            sample_dt: SIM_DT,
            frames,
            steps: step_spans,
        }
    }

    /// Returns the simulated frame closest to `time_s`.
    pub fn frame_at(&self, time_s: f64) -> &ScenarioFrame {
        if self.frames.is_empty() {
            panic!("ScenarioTimeline has no frames");
        }
        let t = time_s.clamp(0.0, self.duration);
        let idx = self
            .frames
            .partition_point(|f| f.time_s < t)
            .min(self.frames.len() - 1);
        &self.frames[idx]
    }
}

fn compute_move_speed_bps(
    move_input: MoveInput,
    crouch: bool,
    lie: bool,
    aim: bool,
    reloading: bool,
    gd: &GunDataParams,
) -> f64 {
    if !move_input.is_moving() {
        return 0.0;
    }
    let mut mult = (1.0 + gd.move_speed_base).max(0.1);
    if aim {
        mult = (mult + gd.move_speed_aim).max(0.1);
    }
    if reloading {
        mult = (mult + gd.move_speed_reload).max(0.1);
    }
    let stance_mult = if lie {
        LIE_SPEED_MULT
    } else if crouch {
        CROUCH_SPEED_MULT
    } else if move_input == MoveInput::Sprint {
        SPRINT_SPEED_MULT
    } else {
        1.0
    };
    BASE_WALK_SPEED_BPS * stance_mult * mult
}

fn ease_out_cubic(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powi(3)
}

fn ease_in_out_sine(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    -((PI * u).cos() - 1.0) * 0.5
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn blend_opt_vec3(
    from: Option<[f64; 3]>,
    to: Option<[f64; 3]>,
    identity: [f64; 3],
    t: f64,
) -> Option<[f64; 3]> {
    match (from, to) {
        (Some(a), Some(b)) => Some(lerp3(a, b, t)),
        (Some(a), None) => Some(lerp3(a, identity, t)),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn blend_opt_quat(from: Option<[f64; 4]>, to: Option<[f64; 4]>, t: f64) -> Option<[f64; 4]> {
    match (from, to) {
        (Some(a), Some(b)) => Some(quat_slerp(a, b, t)),
        (Some(a), None) => Some(quat_slerp(a, [0.0, 0.0, 0.0, 1.0], t)),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn lerp_angle_deg(a: f64, b: f64, t: f64) -> f64 {
    let delta = (b - a + 180.0).rem_euclid(360.0) - 180.0;
    a + delta * t
}

fn lerp_rot_deg(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        lerp_angle_deg(a[0], b[0], t),
        lerp_angle_deg(a[1], b[1], t),
        lerp_angle_deg(a[2], b[2], t),
    ]
}

fn blend_player_frames(from: &PlayerAnimFrame, to: &PlayerAnimFrame, u: f64) -> PlayerAnimFrame {
    let mut out = PlayerAnimFrame::default();
    for bone in [
        "body", "head", "torso", "rightArm", "leftArm", "rightLeg", "leftLeg",
    ] {
        let a = from.get(bone).copied().unwrap_or_default();
        let b = to.get(bone).copied().unwrap_or_default();
        let blended = match (a.active, b.active) {
            (true, true) => PlayerBoneSample {
                pos_px: lerp3(a.pos_px, b.pos_px, u),
                rot_deg: lerp_rot_deg(a.rot_deg, b.rot_deg, u),
                scale: lerp3(a.scale, b.scale, u),
                active: true,
            },
            (true, false) => PlayerBoneSample {
                pos_px: lerp3(a.pos_px, [0.0, 0.0, 0.0], u),
                rot_deg: lerp_rot_deg(a.rot_deg, [0.0, 0.0, 0.0], u),
                scale: lerp3(a.scale, [1.0, 1.0, 1.0], u),
                active: u < 0.999,
            },
            (false, true) => PlayerBoneSample {
                pos_px: lerp3([0.0, 0.0, 0.0], b.pos_px, u),
                rot_deg: lerp_rot_deg([0.0, 0.0, 0.0], b.rot_deg, u),
                scale: lerp3([1.0, 1.0, 1.0], b.scale, u),
                active: true,
            },
            (false, false) => PlayerBoneSample::default(),
        };
        if let Some(dst) = out.get_mut(bone) {
            *dst = blended;
        }
    }
    out
}

/// Lists all bone names hidden by `GunState` rules in `model` for a given evaluated `pose`.
pub fn hidden_bones_summary(model: &BedrockModel, pose: &BedrockPose) -> FxHashSet<String> {
    let mut out = FxHashSet::default();
    for (i, bone) in model.bones.iter().enumerate() {
        if !pose.visible.get(i).copied().unwrap_or(true) {
            out.insert(bone.name.clone());
        }
    }
    out
}
