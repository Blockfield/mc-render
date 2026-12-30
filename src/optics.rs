//! What TaCZ does with a worn attachment: which of its parts it draws, through which view the
//! player aims and which pixels belong to the lens.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::Value;

use crate::assets::{TexImage, Texel};
use crate::bedrock::BedrockModel;

const DEFAULT_FOV: f64 = 70.0;
/// Fragments fainter than this are discarded by the shader of the game.
const FAINTEST: u8 = 26;

/// The display file of an attachment.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachmentDisplay {
    pub scope: bool,
    pub sight: bool,
    pub show_muzzle: bool,
    pub show_mount: bool,
    /// Bone of the gun under `attachment_adapter` that this attachment brings along.
    pub adapter: Option<String>,
    pub laser: Laser,
    views: Vec<usize>,
    views_fov: Vec<f64>,
}

/// The beam that leaves the bone `laser_beam`, in blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Laser {
    pub color: [f32; 3],
    /// Length and width the shooter sees.
    pub own: (f32, f32),
    /// Length and width everyone else sees.
    pub others: (f32, f32),
}

impl Laser {
    pub const BONE: &'static str = "laser_beam";
    const RED: u32 = 0x00ff_0000;

    fn parse(display: &Value) -> Self {
        let config = display.get("laser");
        let number = |name: &str, otherwise: f32| {
            config
                .and_then(|laser| laser.get(name)?.as_f64())
                .map_or(otherwise, |value| value as f32)
        };
        let color = config
            .and_then(|laser| laser.get("default_color")?.as_str())
            .and_then(|hex| u32::from_str_radix(hex.trim_start_matches("0x"), 16).ok())
            .unwrap_or(Self::RED);
        let [_, r, g, b] = color.to_be_bytes();
        Self {
            color: [r, g, b].map(|channel| f32::from(channel) / 255.0),
            own: (number("length", 25.0), number("width", 0.008)),
            others: (
                number("third_person_length", 2.0),
                number("third_person_width", 0.008),
            ),
        }
    }
}

/// Who looks at a gun: only the shooter sees the reticle and the lens, and in a studio, where
/// nobody holds it, there is no laser beam either.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Viewer {
    /// Has raised the sights this far, from 0 to 1.
    Shooter(f64),
    Bystander,
    Studio,
}

impl AttachmentDisplay {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let root: Value = serde_json::from_slice(bytes)
            .map_err(|e| format!("invalid attachment display json: {e}"))?;
        let flag = |name: &str, otherwise: bool| {
            root.get(name).and_then(Value::as_bool).unwrap_or(otherwise)
        };
        let list = |name: &str| root.get(name).and_then(Value::as_array);
        let fov = root
            .get("fov")
            .and_then(Value::as_f64)
            .unwrap_or(DEFAULT_FOV);
        Ok(Self {
            scope: flag("scope", false),
            sight: flag("sight", false),
            show_muzzle: flag("show_muzzle", false),
            show_mount: flag("show_mount", true),
            adapter: root
                .get("adapter")
                .and_then(Value::as_str)
                .map(str::to_owned),
            laser: Laser::parse(&root),
            views: list("views").map_or_else(Vec::new, |views| {
                views
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|view| view as usize)
                    .collect()
            }),
            views_fov: list("views_fov").map_or_else(
                || vec![fov],
                |fovs| fovs.iter().filter_map(Value::as_f64).collect(),
            ),
        })
    }

    /// The bone the eye of an aiming player is put on at a step of the magnification.
    pub fn view_bone(&self, zoom: usize) -> String {
        match self.views.get(zoom % self.views.len().max(1)) {
            None | Some(0 | 1) => "scope_view".to_owned(),
            Some(view) => format!("scope_view_{view}"),
        }
    }

    /// The field of view the gun is drawn with while the player aims.
    pub fn fov(&self, zoom: usize) -> Option<f64> {
        self.views_fov
            .get(zoom % self.views_fov.len().max(1))
            .copied()
    }

    pub fn has_lens(&self) -> bool {
        self.scope || self.sight
    }
}

/// How far the sights are raised and how wide the view of the gun is, by the time of the clip.
#[derive(Debug, Clone, PartialEq)]
pub struct AimTrack(Vec<[f64; 3]>);

impl AimTrack {
    /// Reads `[[seconds, raised from 0 to 1, vertical field of view in degrees], ...]`.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let keys: Vec<[f64; 3]> =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid aim track json: {e}"))?;
        if keys.is_empty() {
            return Err("an aim track needs a key".to_owned());
        }
        if !keys.is_sorted_by(|a, b| a[0] < b[0]) {
            return Err("the keys of an aim track go by time".to_owned());
        }
        if keys.iter().any(|key| !(0.0 < key[2] && key[2] < 180.0)) {
            return Err("a field of view of an aim track is between 0 and 180".to_owned());
        }
        Ok(Self(keys))
    }

    /// How far the sights are raised and the field of view at a moment of the clip.
    pub fn at(&self, seconds: f64) -> (f64, f64) {
        let next = self.0.partition_point(|key| key[0] <= seconds);
        let before = self.0[next.saturating_sub(1)];
        let after = self.0[next.min(self.0.len() - 1)];
        let span = after[0] - before[0];
        let share = if span > 0.0 {
            (seconds - before[0]) / span
        } else {
            0.0
        };
        let between = |k: usize| before[k] + (after[k] - before[k]) * share;
        (between(1), between(2))
    }
}

/// What a bone of an attachment is for the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Plain,
    Body,
    Ring,
    Ocular(usize),
    Division(usize),
}

/// One eyepiece; `scope` tells the magnifying ones of a scope that carries a sight as well.
#[derive(Debug, Clone)]
pub struct Ocular {
    pub bone: String,
    pub scope: bool,
}

/// The parts of an attachment the game draws one by one.
#[derive(Debug, Clone, Default)]
pub struct Optics {
    pub parts: Vec<Part>,
    pub oculars: Vec<Ocular>,
    pub divisions: usize,
}

impl Optics {
    pub fn of(model: &BedrockModel) -> Self {
        let mut numbered = BTreeMap::new();
        for bone in &model.bones {
            if let Some((number, scope)) = ocular_name(&bone.name) {
                let bone = bone.name.clone();
                numbered.insert(number, Ocular { bone, scope });
            }
        }
        let oculars: Vec<Ocular> = numbered.into_values().collect();
        let divisions = (1..)
            .take_while(|&number| model.bone_index.contains_key(&division_name(number)))
            .count();
        let mut parts: Vec<Part> = Vec::with_capacity(model.bones.len());
        for bone in &model.bones {
            let name = bone.name.as_str();
            let own = match name {
                "scope_body" => Some(Part::Body),
                "ocular_ring" => Some(Part::Ring),
                _ => oculars
                    .iter()
                    .position(|ocular| ocular.bone == name)
                    .map(Part::Ocular)
                    .or_else(|| {
                        (0..divisions)
                            .find(|index| division_name(index + 1) == name)
                            .map(Part::Division)
                    }),
            };
            let inherited = bone.parent.map_or(Part::Plain, |parent| parts[parent]);
            parts.push(own.unwrap_or(inherited));
        }
        Self {
            parts,
            oculars,
            divisions,
        }
    }
}

/// A strip that fades out along `u` the way the beam does with the distance.
pub fn fading() -> Arc<TexImage> {
    const STEPS: usize = 256;
    let pix = (0..STEPS)
        .map(|step| Texel {
            r: 255,
            g: 255,
            b: 255,
            a: (STEPS - 1 - step) as u8,
        })
        .collect();
    Arc::new(TexImage {
        has_transparent: true,
        has_translucent: true,
        pix,
        w: STEPS,
        h: 1,
        mips: Default::default(),
    })
}

fn division_name(number: usize) -> String {
    match number {
        1 => "division".to_owned(),
        _ => format!("division_{number}"),
    }
}

fn ocular_name(name: &str) -> Option<(u32, bool)> {
    let rest = name.strip_prefix("ocular")?;
    let (rest, scope) = if let Some(rest) = rest.strip_prefix("_scope") {
        (rest, true)
    } else {
        (rest.strip_prefix("_sight").unwrap_or(rest), false)
    };
    if rest.is_empty() {
        return Some((1, scope));
    }
    let number = rest.strip_prefix('_')?.parse().ok()?;
    Some((number, scope))
}

/// Whether the game cuts the round opening of a scope: it stamps it with the first texel.
pub fn opens(texture: &TexImage) -> bool {
    texture.pix.first().is_some_and(|texel| texel.a >= FAINTEST)
}

/// The same texture with every texel the shader keeps made solid.
pub fn solid(texture: &TexImage) -> Arc<TexImage> {
    let pix: Vec<Texel> = texture
        .pix
        .iter()
        .map(|texel| Texel {
            a: if texel.a >= FAINTEST { 255 } else { 0 },
            ..*texel
        })
        .collect();
    Arc::new(TexImage {
        has_transparent: pix.iter().any(|texel| texel.a == 0),
        has_translucent: false,
        pix,
        w: texture.w,
        h: texture.h,
        mips: Default::default(),
    })
}
