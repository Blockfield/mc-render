//! Rest-pose geometry for the special block renderers in Java Edition 1.21.
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::assets::{
    AssetPack, BakedElement, BakedFace, BakedModel, FACE_EAST, FACE_NORTH, FACE_SOUTH, FACE_WEST,
    TexImage, Texel,
};
use crate::math::{Aabb, Affine3x4};
use crate::nbt::NbtValue;
use crate::world::dye_rgb;

type Props = BTreeMap<String, String>;
type Tags = FxHashMap<String, NbtValue>;

pub(crate) fn kind(name: &str) -> Option<&str> {
    Some(match name {
        "chest" | "trapped_chest" | "ender_chest" | "decorated_pot" | "lectern" | "bell" => name,
        "campfire" | "soul_campfire" => "campfire",
        "beacon" => "beacon",
        "conduit" => "conduit",
        "spawner" => "mob_spawner",
        "moving_piston" => "piston",
        "shulker_box" => "shulker_box",
        _ if name.ends_with("_shulker_box") => "shulker_box",
        _ if name.ends_with("_banner") => "banner",
        _ if skull_texture(name).is_some() => "skull",
        _ if name.ends_with("_bed") => "bed",
        _ => return None,
    })
}

/// Block name for a block-entity id whose block bakes to air/invisible (its
/// chunk def carries no name or props, so the loader matches by entity id).
pub(crate) fn block_for_entity(id: &str) -> Option<&'static str> {
    Some(match id {
        "beacon" => "beacon",
        "conduit" => "conduit",
        "mob_spawner" => "spawner",
        "piston" => "moving_piston",
        _ => return None,
    })
}

/// Whether a missing bake must be counted: the block model alone leaves
/// nothing visible (a beacon casing or spawner cage still draws, so a missing
/// beam or unknown spawner entity is not silent on its own).
pub(crate) fn counts_when_missing(name: &str) -> bool {
    matches!(name, "beacon" | "conduit" | "moving_piston")
}

pub(crate) fn is_player_head(name: &str) -> bool {
    matches!(skull_texture(name), Some(("player/wide/steve", _)))
}

/// Piston facing from the block entity (`facing` direction id 0..=5).
pub(crate) fn piston_facing(tags: &Tags) -> Option<&'static str> {
    Some(match tags.get("facing").and_then(NbtValue::as_i32)? {
        0 => "down",
        1 => "up",
        2 => "north",
        3 => "south",
        4 => "west",
        5 => "east",
        _ => return None,
    })
}

/// Geometry for a `builtin/entity` item stack (shield, trident, chest/bed/banner/
/// head/shulker/pot items): the existing block-entity models where one exists,
/// a static shield/trident model when the pack has its entity texture, else
/// `None` (the caller counts the item instead of drawing a cube). `components`
/// is the stack's `minecraft:*` component map; banner patterns, banner base
/// color and pot sherds are translated to the block-entity tag shapes.
pub(crate) fn bake_item(
    assets: &AssetPack,
    item_id: &str,
    components: Option<&Tags>,
) -> Option<BakedModel> {
    let (ns, path) = crate::assets::split_ns(item_id);
    if ns != "minecraft" {
        return None;
    }
    let empty_props: Props = BTreeMap::new();
    let empty_tags: Tags = FxHashMap::default();
    let tags = |key: &str| {
        components
            .and_then(|c| c.get(key))
            .filter(|v| !matches!(v, NbtValue::Skipped))
    };
    if path == "shield" {
        return shield(assets);
    }
    if path == "trident" {
        return trident(assets);
    }
    if path == "chest" || path == "trapped_chest" || path == "ender_chest" {
        return bake(assets, path, &empty_props, &empty_tags).map(|(model, _)| model);
    }
    if path == "decorated_pot" {
        let mut adapted: Tags = FxHashMap::default();
        if let Some(sherds) = tags("minecraft:pot_decorations") {
            adapted.insert("sherds".to_owned(), owned_value(sherds));
        }
        return bake(assets, path, &empty_props, &adapted).map(|(model, _)| model);
    }
    if path.strip_suffix("_bed").is_some() {
        return bake(assets, path, &empty_props, &empty_tags).map(|(model, _)| model);
    }
    if path == "shulker_box" || path.ends_with("_shulker_box") {
        return bake(assets, path, &empty_props, &empty_tags).map(|(model, _)| model);
    }
    if path.ends_with("_banner") {
        let fallback = path.strip_suffix("_banner").unwrap_or("white");
        let color = tags("minecraft:base_color")
            .and_then(NbtValue::as_str)
            .unwrap_or(fallback);
        let mut adapted: Tags = FxHashMap::default();
        if let Some(patterns) = tags("minecraft:banner_patterns") {
            adapted.insert("patterns".to_owned(), owned_value(patterns));
        }
        let name = format!("{color}_banner");
        return bake(assets, &name, &empty_props, &adapted).map(|(model, _)| model);
    }
    if path.ends_with("_head") || path.ends_with("_skull") {
        return bake(assets, path, &empty_props, &empty_tags).map(|(model, _)| model);
    }
    None
}

/// Deep copy of one tag value: item components are borrowed from the entity
/// NBT, but the block-entity bakers take an owned tag map.
fn owned_value(value: &NbtValue) -> NbtValue {
    match value {
        NbtValue::Byte(v) => NbtValue::Byte(*v),
        NbtValue::Short(v) => NbtValue::Short(*v),
        NbtValue::Int(v) => NbtValue::Int(*v),
        NbtValue::Long(v) => NbtValue::Long(*v),
        NbtValue::Float(v) => NbtValue::Float(*v),
        NbtValue::Double(v) => NbtValue::Double(*v),
        NbtValue::LightArray(v) => NbtValue::LightArray(v.clone()),
        NbtValue::Skipped => NbtValue::Skipped,
        NbtValue::String(v) => NbtValue::String(v.clone()),
        NbtValue::List(v) => NbtValue::List(v.iter().map(owned_value).collect()),
        NbtValue::Compound(v) => {
            NbtValue::Compound(v.iter().map(|(k, x)| (k.clone(), owned_value(x))).collect())
        }
        NbtValue::LongArray(v) => NbtValue::LongArray(v.clone()),
    }
}

/// Static shield from the entity texture: a flat board plus grip. Box UVs are
/// approximate (the client builds the shield from `ShieldModel` parts), but
/// every face samples the real texture instead of a fallback cube.
fn shield(assets: &AssetPack) -> Option<BakedModel> {
    let atlas = Atlas::load(assets, "shield_base_nopattern", [64.0, 64.0])?;
    let pose = Affine3x4::IDENTITY;
    let elements = vec![
        atlas.part([3.0, 1.0, 7.0], [10.0, 14.0, 1.5], [0.0, 0.0], pose),
        atlas.part([6.5, 4.0, 8.5], [3.0, 8.0, 1.5], [52.0, 8.0], pose),
    ];
    Some(BakedModel {
        elements,
        tris: Vec::new(),
        invisible: false,
        full_opaque: false,
        is_full_cube: false,
        transparent: false,
        is_water: false,
        cull_same_neighbor: false,
        cullface_dirs: 0,
        fusion_unresolved: false,
        light_level: 0,
    })
}

/// Static trident from the entity texture: shaft, guard and three prongs.
fn trident(assets: &AssetPack) -> Option<BakedModel> {
    let atlas = Atlas::load(assets, "trident", [64.0, 32.0])?;
    let pose = Affine3x4::IDENTITY;
    let elements = vec![
        atlas.part([7.5, 0.0, 7.5], [1.0, 22.0, 1.0], [0.0, 0.0], pose),
        atlas.part([4.0, 22.0, 7.0], [8.0, 1.5, 2.0], [0.0, 22.0], pose),
        atlas.part([4.25, 23.5, 7.25], [1.0, 6.0, 1.5], [8.0, 22.0], pose),
        atlas.part([7.5, 23.5, 7.25], [1.0, 7.0, 1.5], [12.0, 22.0], pose),
        atlas.part([10.75, 23.5, 7.25], [1.0, 6.0, 1.5], [16.0, 22.0], pose),
    ];
    Some(BakedModel {
        elements,
        tris: Vec::new(),
        invisible: false,
        full_opaque: false,
        is_full_cube: false,
        transparent: false,
        is_water: false,
        cull_same_neighbor: false,
        cullface_dirs: 0,
        fusion_unresolved: false,
        light_level: 0,
    })
}

/// Returns the special geometry and whether it replaces the block model.
pub(crate) fn bake(
    assets: &AssetPack,
    name: &str,
    props: &Props,
    tags: &Tags,
) -> Option<(BakedModel, bool)> {
    let facing = props.get("facing").map_or(
        if name.ends_with("shulker_box") {
            "up"
        } else {
            "south"
        },
        String::as_str,
    );
    let yaw = match facing {
        "west" => -FRAC_PI_2,
        "north" => PI,
        "east" => FRAC_PI_2,
        _ => 0.0,
    };
    let rotation = props
        .get("rotation")
        .and_then(|v| v.parse::<u8>().ok())
        .map_or(0.0, |v| -f64::from(v) * TAU / 16.0);
    let mut elements = Vec::new();
    let replace = match kind(name)? {
        "chest" | "trapped_chest" | "ender_chest" => {
            let texture = match name {
                "trapped_chest" => "trapped",
                "ender_chest" => "ender",
                _ => "normal",
            };
            let (suffix, x, width, lock_x, lock_width) = match props.get("type").map(String::as_str)
            {
                Some("left") if name != "ender_chest" => ("_left", 0.0, 15.0, 0.0, 1.0),
                Some("right") if name != "ender_chest" => ("_right", 1.0, 15.0, 15.0, 1.0),
                _ => ("", 1.0, 14.0, 7.0, 2.0),
            };
            let atlas = Atlas::load(assets, &format!("chest/{texture}{suffix}"), [64.0, 64.0])?;
            let pose = around_center(rot_y(yaw));
            elements.push(atlas.part([x, 0.0, 1.0], [width, 10.0, 14.0], [0.0, 19.0], pose));
            elements.push(atlas.part([x, 9.0, 1.0], [width, 5.0, 14.0], [0.0, 0.0], pose));
            elements.push(atlas.part(
                [lock_x, 7.0, 14.0],
                [lock_width, 4.0, 1.0],
                [0.0, 0.0],
                pose,
            ));
            true
        }
        "bed" => {
            let color = name.strip_suffix("_bed")?;
            let atlas = Atlas::load(assets, &format!("bed/{color}"), [64.0, 64.0])?;
            let pose = Affine3x4::translation(0.0, 9.0 / 16.0, 0.0)
                .mul(&rot_x(FRAC_PI_2))
                .mul(&around_center(rot_z(PI - yaw)));
            let head = props.get("part").is_some_and(|v| v == "head");
            let (v, legs) = if head {
                (0.0, [(0.0, 0.0, FRAC_PI_2, 6.0), (-16.0, 0.0, PI, 18.0)])
            } else {
                (
                    22.0,
                    [
                        (0.0, -16.0, 0.0, 0.0),
                        (-16.0, -16.0, 3.0 * FRAC_PI_2, 12.0),
                    ],
                )
            };
            elements.push(atlas.part([0.0; 3], [16.0, 16.0, 6.0], [0.0, v], pose));
            for (x, z, angle, v) in legs {
                let leg = pose.mul(&rot_z(angle).mul(&rot_x(FRAC_PI_2)));
                elements.push(atlas.part([x, 6.0, z], [3.0; 3], [50.0, v], leg));
            }
            true
        }
        "shulker_box" => {
            let texture = name.strip_suffix("_shulker_box").map_or_else(
                || "shulker/shulker".to_owned(),
                |color| format!("shulker/shulker_{color}"),
            );
            let atlas = Atlas::load(assets, &texture, [64.0, 64.0])?;
            let direction = match facing {
                "up" => Affine3x4::IDENTITY,
                "down" => rot_x(PI),
                _ => rot_y(PI - yaw).mul(&rot_x(FRAC_PI_2)),
            };
            let pose = Affine3x4::translation(0.5, 0.5, 0.5)
                .mul(&direction)
                .mul(&Affine3x4::scale(0.9995, -0.9995, -0.9995))
                .mul(&Affine3x4::translation(0.0, -1.0, 0.0));
            elements.push(atlas.part([-8.0, 8.0, -8.0], [16.0, 12.0, 16.0], [0.0, 0.0], pose));
            elements.push(atlas.part([-8.0, 16.0, -8.0], [16.0, 8.0, 16.0], [0.0, 28.0], pose));
            true
        }
        "banner" => {
            let (color, wall) = if let Some(color) = name.strip_suffix("_wall_banner") {
                (color, true)
            } else {
                (name.strip_suffix("_banner")?, false)
            };
            elements = banner(assets, color, wall.then_some(yaw), rotation, tags)?;
            true
        }
        "skull" => {
            let wall = name.contains("_wall_");
            let (texture, size) = skull_texture(name)?;
            let atlas = Atlas::load(assets, texture, size)?;
            let origin = if wall {
                let (x, _, z) = rot_y(yaw).apply_dir(0.0, 0.0, 0.25);
                Affine3x4::translation(0.5 - x, 0.25, 0.5 - z)
            } else {
                Affine3x4::translation(0.5, 0.0, 0.5)
            };
            let pose = origin
                .mul(&rot_y(if wall { yaw + PI } else { rotation }))
                .mul(&Affine3x4::scale(-1.0, -1.0, 1.0));
            skull(&mut elements, &atlas, texture, pose);
            true
        }
        "decorated_pot" => {
            elements = pot(assets, tags, around_center(rot_y(PI + yaw)))?;
            true
        }
        "lectern" => {
            if !props.get("has_book").is_some_and(|v| v == "true") {
                return None;
            }
            elements = book(assets, yaw)?;
            false
        }
        "bell" => {
            let atlas = Atlas::load(assets, "bell/bell_body", [32.0, 32.0])?;
            elements.push(atlas.part(
                [5.0, 6.0, 5.0],
                [6.0, 7.0, 6.0],
                [0.0, 0.0],
                Affine3x4::IDENTITY,
            ));
            elements.push(atlas.part(
                [4.0, 4.0, 4.0],
                [8.0, 2.0, 8.0],
                [0.0, 13.0],
                Affine3x4::IDENTITY,
            ));
            false
        }
        "campfire" => {
            // The logs and crossed fire sprites are vanilla block models.
            for (slot, id) in tags
                .get("Items")
                .and_then(NbtValue::as_list)
                .into_iter()
                .flatten()
                .filter_map(|item| {
                    let item = item.as_compound()?;
                    let slot = item.get("Slot")?.as_i32()?;
                    let id = item.get("id")?.as_str()?;
                    (0..4).contains(&slot).then_some((slot, id))
                })
                .take(4)
            {
                let Some(item) = assets.resolve_item(id) else {
                    continue;
                };
                let pose = Affine3x4::translation(0.5, 0.44921875, 0.5)
                    .mul(&rot_y(yaw + f64::from(slot) * FRAC_PI_2))
                    .mul(&rot_x(FRAC_PI_2))
                    .mul(&Affine3x4::translation(-0.3125, -0.3125, 0.0))
                    .mul(&Affine3x4::scale(0.375, 0.375, 0.375))
                    .mul(&Affine3x4::translation(-0.5, -0.5, -0.5));
                let inverse = pose.invert().expect("campfire item transform");
                elements.extend(item.model.elements.iter().cloned().map(|mut part| {
                    part.has_rot = true;
                    part.inv_mat = part.inv_mat.mul(&inverse);
                    part.fwd_rot = Affine3x4::normal_matrix_from_inverse(&part.inv_mat);
                    part.bounds = part.bounds.transform(&pose);
                    part
                }));
            }
            false
        }
        "beacon" => {
            // The glass casing is the block model; the beam is extra geometry.
            // The caller only bakes active beacons (saved levels plus pyramid).
            elements = beam(assets)?;
            false
        }
        "conduit" => {
            elements = conduit_shell(assets)?;
            false
        }
        "mob_spawner" => {
            // The cage is the block model. Draw the SpawnData entity as a
            // miniature when this renderer has a model for it, else rely on
            // the cage alone (visible, so no warning).
            elements = spawner_contents(assets, tags)?;
            false
        }
        "piston" => {
            elements = piston_head(assets, props, tags)?;
            false
        }
        _ => return None,
    };
    if elements.is_empty() {
        return None;
    }
    Some((
        BakedModel {
            elements,
            tris: Vec::new(),
            invisible: false,
            full_opaque: false,
            is_full_cube: false,
            transparent: false,
            is_water: false,
            cull_same_neighbor: false,
            cullface_dirs: 0,
            fusion_unresolved: false,
            light_level: 0,
        },
        replace,
    ))
}

struct Atlas {
    tex: Arc<TexImage>,
    size: [f32; 2],
}

impl Atlas {
    fn load(assets: &AssetPack, path: &str, size: [f32; 2]) -> Option<Self> {
        Some(Self {
            tex: assets.texture(&format!("entity/{path}"))?,
            size,
        })
    }

    fn part(&self, from: [f64; 3], size: [f64; 3], uv: [f32; 2], pose: Affine3x4) -> BakedElement {
        self.deformed_part(from, size, uv, pose, 0.0)
    }

    fn deformed_part(
        &self,
        [x, y, z]: [f64; 3],
        [w, h, d]: [f64; 3],
        [u, v]: [f32; 2],
        pose: Affine3x4,
        expand: f64,
    ) -> BakedElement {
        let b = Aabb::new(
            (x - expand) / 16.0,
            (y - expand) / 16.0,
            (z - expand) / 16.0,
            (x + w + expand) / 16.0,
            (y + h + expand) / 16.0,
            (z + d + expand) / 16.0,
        );
        let (w, h, d) = (w as f32, h as f32, d as f32);
        // ModelPart.Cube unwrap, converted to the ray tracer's face-local UV axes.
        let faces = [
            [u + d, v, u + d + w, v + d],
            [u + d + w, v + d, u + d + 2.0 * w, v],
            [u + d + w, v + d + h, u + d, v + d],
            [u + 2.0 * d + 2.0 * w, v + d + h, u + 2.0 * d + w, v + d],
            [u + d, v + d + h, u, v + d],
            [u + 2.0 * d + w, v + d + h, u + d + w, v + d],
        ]
        .map(|rect| self.face(rect));
        let inverse = pose.invert().expect("block entity part transform");
        BakedElement {
            box_aabb: b,
            faces,
            has_rot: pose.0 != Affine3x4::IDENTITY.0,
            inv_mat: inverse,
            fwd_rot: Affine3x4::normal_matrix_from_inverse(&inverse),
            bounds: b.transform(&pose),
            single_sided: false,
        }
    }

    fn face(&self, [u0, v0, u1, v1]: [f32; 4]) -> BakedFace {
        let [w, h] = self.size;
        BakedFace {
            present: true,
            tex: Some(self.tex.clone()),
            u0: u0 / w,
            v0: v0 / h,
            u1: u1 / w,
            v1: v1 / h,
            ..Default::default()
        }
    }
}

fn rot_x(angle: f64) -> Affine3x4 {
    Affine3x4::from_axis_angle(1.0, 0.0, 0.0, angle)
}

fn rot_y(angle: f64) -> Affine3x4 {
    Affine3x4::from_axis_angle(0.0, 1.0, 0.0, angle)
}

fn rot_z(angle: f64) -> Affine3x4 {
    Affine3x4::from_axis_angle(0.0, 0.0, 1.0, angle)
}

fn around_center(rotation: Affine3x4) -> Affine3x4 {
    Affine3x4::translation(0.5, 0.5, 0.5)
        .mul(&rotation)
        .mul(&Affine3x4::translation(-0.5, -0.5, -0.5))
}

fn skull_texture(name: &str) -> Option<(&'static str, [f32; 2])> {
    let mob = name
        .strip_suffix("_head")
        .or_else(|| name.strip_suffix("_skull"))?;
    Some(match mob.strip_suffix("_wall").unwrap_or(mob) {
        "player" => ("player/wide/steve", [64.0, 64.0]),
        "skeleton" => ("skeleton/skeleton", [64.0, 32.0]),
        "wither_skeleton" => ("skeleton/wither_skeleton", [64.0, 32.0]),
        "zombie" => ("zombie/zombie", [64.0, 64.0]),
        "creeper" => ("creeper/creeper", [64.0, 32.0]),
        "piglin" => ("piglin/piglin", [64.0, 64.0]),
        "dragon" => ("enderdragon/dragon", [256.0, 256.0]),
        _ => return None,
    })
}

fn skull(elements: &mut Vec<BakedElement>, atlas: &Atlas, texture: &str, pose: Affine3x4) {
    match texture {
        "enderdragon/dragon" => {
            let pose = pose
                .mul(&Affine3x4::translation(0.0, -0.374375, 0.0))
                .mul(&Affine3x4::scale(0.75, 0.75, 0.75));
            for (from, size, uv) in [
                ([-6.0, -1.0, -24.0], [12.0, 5.0, 16.0], [176.0, 44.0]),
                ([-8.0, -8.0, -10.0], [16.0; 3], [112.0, 30.0]),
                ([-5.0, -12.0, -4.0], [2.0, 4.0, 6.0], [0.0, 0.0]),
                ([3.0, -12.0, -4.0], [2.0, 4.0, 6.0], [0.0, 0.0]),
                ([-5.0, -3.0, -22.0], [2.0, 2.0, 4.0], [112.0, 0.0]),
                ([3.0, -3.0, -22.0], [2.0, 2.0, 4.0], [112.0, 0.0]),
            ] {
                elements.push(atlas.part(from, size, uv, pose));
            }
            let jaw = pose
                .mul(&Affine3x4::translation(0.0, 4.0 / 16.0, -8.0 / 16.0))
                .mul(&rot_x(0.2));
            elements.push(atlas.part([-6.0, 0.0, -16.0], [12.0, 4.0, 16.0], [176.0, 65.0], jaw));
        }
        "piglin/piglin" => {
            elements.push(atlas.part([-5.0, -8.0, -4.0], [10.0, 8.0, 8.0], [0.0, 0.0], pose));
            elements.push(atlas.part([-2.0, -4.0, -5.0], [4.0, 4.0, 1.0], [31.0, 1.0], pose));
            for (side, u) in [(-1.0, 39.0), (1.0, 51.0)] {
                let ear = pose
                    .mul(&Affine3x4::translation(side * 4.5 / 16.0, -6.0 / 16.0, 0.0))
                    .mul(&rot_z(-side * PI / 6.0));
                elements.push(atlas.part(
                    [if side < 0.0 { -1.0 } else { 0.0 }, 0.0, -2.0],
                    [1.0, 5.0, 4.0],
                    [u, 6.0],
                    ear,
                ));
            }
        }
        _ => {
            elements.push(atlas.part([-4.0, -8.0, -4.0], [8.0; 3], [0.0, 0.0], pose));
            if texture.starts_with("player/") || texture.starts_with("zombie/") {
                elements.push(atlas.deformed_part(
                    [-4.0, -8.0, -4.0],
                    [8.0; 3],
                    [32.0, 0.0],
                    pose,
                    0.25,
                ));
            }
        }
    }
}

fn banner(
    assets: &AssetPack,
    color: &str,
    wall_yaw: Option<f64>,
    rotation: f64,
    tags: &Tags,
) -> Option<Vec<BakedElement>> {
    let wood = Atlas::load(assets, "banner_base", [64.0, 64.0])?;
    let base = assets.texture("entity/banner/base");
    let mut layers = Vec::new();
    if let Some(base) = &base {
        layers.push((base.clone(), dye_rgb(color)));
    }
    for layer in tags
        .get("patterns")
        .and_then(NbtValue::as_list)
        .into_iter()
        .flatten()
        .take(16)
    {
        let Some(layer) = layer.as_compound() else {
            continue;
        };
        let (Some(pattern), Some(dye)) = (
            layer.get("pattern").and_then(NbtValue::as_str),
            layer.get("color").and_then(NbtValue::as_str),
        ) else {
            continue;
        };
        let (ns, path) = crate::assets::split_ns(pattern);
        if let Some(texture) = assets.texture(&format!("{ns}:entity/banner/{path}")) {
            layers.push((texture, dye_rgb(dye)));
        }
    }
    // Flatten the pattern alpha onto the cloth so every pattern remains visible
    // at the same depth as the flag, in NBT order.
    let width = wood.tex.w.min(128);
    let height = wood.tex.h.min(128);
    let mut pix = Vec::with_capacity(width * height);
    let [base_r, base_g, base_b] = dye_rgb(color);
    for y in 0..height {
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let v = (y as f32 + 0.5) / height as f32;
            let mut pixel = wood.tex.sample(u, v);
            if base.is_none() {
                let tint = |channel, dye| (u16::from(channel) * u16::from(dye) / 255) as u8;
                pixel.r = tint(pixel.r, base_r);
                pixel.g = tint(pixel.g, base_g);
                pixel.b = tint(pixel.b, base_b);
            }
            for (texture, [r, g, b]) in &layers {
                let layer = texture.sample(u, v);
                let a = u32::from(layer.a);
                let mix = |under, above, dye| {
                    ((u32::from(under) * (255 - a) + u32::from(above) * u32::from(dye) * a / 255)
                        / 255) as u8
                };
                pixel = Texel {
                    r: mix(pixel.r, layer.r, *r),
                    g: mix(pixel.g, layer.g, *g),
                    b: mix(pixel.b, layer.b, *b),
                    a: pixel.a.max(layer.a),
                };
            }
            pix.push(pixel);
        }
    }
    let flag = Atlas {
        tex: Arc::new(TexImage {
            w: width,
            h: height,
            pix,
            has_transparent: wood.tex.has_transparent,
            has_translucent: false,
        }),
        size: wood.size,
    };
    let pose = if let Some(yaw) = wall_yaw {
        Affine3x4::translation(0.5, -1.0 / 6.0, 0.5)
            .mul(&rot_y(yaw))
            .mul(&Affine3x4::translation(0.0, -0.3125, -0.4375))
    } else {
        Affine3x4::translation(0.5, 0.5, 0.5).mul(&rot_y(rotation))
    }
    .mul(&Affine3x4::scale(2.0 / 3.0, -2.0 / 3.0, -2.0 / 3.0));
    let mut parts = vec![
        wood.part([-10.0, -32.0, -1.0], [20.0, 2.0, 2.0], [0.0, 42.0], pose),
        flag.part(
            [-10.0, 0.0, -2.0],
            [20.0, 40.0, 1.0],
            [0.0, 0.0],
            pose.mul(&Affine3x4::translation(0.0, -2.0, 0.0))
                .mul(&rot_x(-0.0125 * PI)),
        ),
    ];
    if wall_yaw.is_none() {
        parts.push(wood.part([-1.0, -30.0, -1.0], [2.0, 42.0, 2.0], [44.0, 0.0], pose));
    }
    Some(parts)
}

fn pot(assets: &AssetPack, tags: &Tags, pose: Affine3x4) -> Option<Vec<BakedElement>> {
    let base = Atlas::load(assets, "decorated_pot/decorated_pot_base", [32.0, 32.0])?;
    let plain = Atlas::load(assets, "decorated_pot/decorated_pot_side", [16.0, 16.0])?;
    let mut body = base.part([1.0, 0.0, 1.0], [14.0, 16.0, 14.0], [0.0, 0.0], pose);
    body.faces[0] = base.face([0.0, 13.0, 14.0, 27.0]);
    body.faces[1] = base.face([14.0, 13.0, 28.0, 27.0]);
    let sherds = tags
        .get("sherds")
        .and_then(NbtValue::as_list)
        .unwrap_or_default();
    for (i, side) in [FACE_NORTH, FACE_WEST, FACE_EAST, FACE_SOUTH]
        .into_iter()
        .enumerate()
    {
        let pattern = sherds
            .get(i)
            .and_then(NbtValue::as_str)
            .and_then(|id| {
                let (ns, name) = crate::assets::split_ns(id);
                (ns == "minecraft")
                    .then_some(name)?
                    .strip_suffix("_pottery_sherd")
            })
            .and_then(|pattern| {
                Atlas::load(
                    assets,
                    &format!("decorated_pot/{pattern}_pottery_pattern"),
                    [16.0, 16.0],
                )
            });
        body.faces[side] = pattern
            .as_ref()
            .unwrap_or(&plain)
            .face([1.0, 0.0, 15.0, 16.0]);
    }
    let neck = pose
        .mul(&Affine3x4::translation(0.0, 37.0 / 16.0, 1.0))
        .mul(&rot_x(PI));
    Some(vec![
        body,
        base.deformed_part([4.0, 17.0, 4.0], [8.0, 3.0, 8.0], [0.0, 0.0], neck, -0.1),
        base.deformed_part([5.0, 20.0, 5.0], [6.0, 1.0, 6.0], [0.0, 5.0], neck, 0.2),
    ])
}

fn book(assets: &AssetPack, yaw: f64) -> Option<Vec<BakedElement>> {
    let atlas = Atlas::load(assets, "enchanting_table_book", [64.0, 32.0])?;
    let pose = Affine3x4::translation(0.5, 1.0625, 0.5)
        .mul(&rot_y(yaw - FRAC_PI_2))
        .mul(&rot_z(3.0 * PI / 8.0))
        .mul(&Affine3x4::translation(0.0, -0.125, 0.0));
    let spread = 1.32_f64;
    let left = pose.mul(&rot_y(PI + spread));
    let right = pose.mul(&rot_y(-spread));
    let pages = pose.mul(&Affine3x4::translation(spread.sin() / 16.0, 0.0, 0.0));
    Some(vec![
        atlas.part(
            [-6.0, -5.0, -0.005],
            [6.0, 10.0, 0.005],
            [0.0, 0.0],
            left.mul(&Affine3x4::translation(0.0, 0.0, -1.0 / 16.0)),
        ),
        atlas.part(
            [0.0, -5.0, -0.005],
            [6.0, 10.0, 0.005],
            [16.0, 0.0],
            right.mul(&Affine3x4::translation(0.0, 0.0, 1.0 / 16.0)),
        ),
        atlas.part(
            [-1.0, -5.0, 0.0],
            [2.0, 10.0, 0.005],
            [12.0, 0.0],
            pose.mul(&rot_y(FRAC_PI_2)),
        ),
        atlas.part(
            [0.0, -4.0, -0.99],
            [5.0, 8.0, 1.0],
            [0.0, 10.0],
            pages.mul(&rot_y(spread)),
        ),
        atlas.part(
            [0.0, -4.0, -0.01],
            [5.0, 8.0, 1.0],
            [12.0, 10.0],
            pages.mul(&rot_y(-spread)),
        ),
        atlas.part(
            [0.0, -4.0, 0.0],
            [5.0, 8.0, 0.005],
            [24.0, 10.0],
            pages.mul(&rot_y(spread * 0.8)),
        ),
        atlas.part(
            [0.0, -4.0, 0.0],
            [5.0, 8.0, 0.005],
            [24.0, 10.0],
            pages.mul(&rot_y(-spread * 0.8)),
        ),
    ])
}

/// Static beacon beam: a translucent emissive column above the block. The
/// caller only bakes active beacons (saved levels plus pyramid), so no beam
/// here always means a missing texture.
fn beam(assets: &AssetPack) -> Option<Vec<BakedElement>> {
    let atlas = Atlas::load(assets, "beacon_beam", [16.0, 16.0])?;
    // Vanilla beams reach the sky; the snapshot caps the column at 64 blocks.
    let mut part = atlas.part(
        [6.5, 16.0, 6.5],
        [3.0, 1024.0, 3.0],
        [0.0, 0.0],
        Affine3x4::IDENTITY,
    );
    for face in &mut part.faces {
        face.translucent = true;
        face.emissive = true;
        face.shade = false;
    }
    Some(vec![part])
}

/// Static conduit shell: the outer cage plus the core. Box UVs are approximate
/// (the client builds the shell from `ConduitModel` parts), but every face
/// samples the real texture instead of a fallback cube.
fn conduit_shell(assets: &AssetPack) -> Option<Vec<BakedElement>> {
    let cage = Atlas::load(assets, "conduit/cage", [32.0, 16.0]);
    let core = Atlas::load(assets, "conduit/base", [32.0, 16.0]);
    let shell = cage.as_ref().or(core.as_ref())?;
    let mut elements = vec![shell.part(
        [4.5, 4.5, 4.5],
        [7.0, 7.0, 7.0],
        [0.0, 0.0],
        Affine3x4::IDENTITY,
    )];
    if let Some(core) = &core {
        elements.push(core.part(
            [6.5, 6.5, 6.5],
            [3.0, 3.0, 3.0],
            [0.0, 0.0],
            Affine3x4::IDENTITY,
        ));
    }
    Some(elements)
}

/// Spawner contents: the `SpawnData` entity as a miniature when this renderer
/// has a block model for its id (blocks, not mobs), else `None` so the caller
/// falls back to the cage block model alone.
fn spawner_contents(assets: &AssetPack, tags: &Tags) -> Option<Vec<BakedElement>> {
    let data = tags.get("SpawnData")?.as_compound()?;
    let id = data
        .get("entity")
        .and_then(NbtValue::as_compound)
        .and_then(|entity| entity.get("id"))
        .and_then(NbtValue::as_str)
        .or_else(|| data.get("id").and_then(NbtValue::as_str))?;
    let model = assets.resolve_model(id, &Props::new(), &format!("spawner_inner:{id}"))?;
    if model.elements.is_empty() {
        return None;
    }
    // Miniature on the cage floor, like the spinning client entity frozen.
    let pose = Affine3x4::translation(0.5, 0.2, 0.5)
        .mul(&Affine3x4::scale(0.4375, 0.4375, 0.4375))
        .mul(&Affine3x4::translation(-0.5, -0.5, -0.5));
    let inverse = pose.invert().expect("spawner inner transform");
    Some(
        model
            .elements
            .iter()
            .cloned()
            .map(|mut part| {
                part.has_rot = true;
                part.inv_mat = part.inv_mat.mul(&inverse);
                part.fwd_rot = Affine3x4::normal_matrix_from_inverse(&part.inv_mat);
                part.bounds = part.bounds.transform(&pose);
                part
            })
            .collect(),
    )
}

/// Moving-piston head plus the pushed block, frozen fully extended: the
/// `piston_head` variant by facing/type plus the `blockState` model one cell
/// further along the facing. `None` only when the head itself is missing.
fn piston_head(assets: &AssetPack, props: &Props, tags: &Tags) -> Option<Vec<BakedElement>> {
    let facing = props
        .get("facing")
        .map(String::as_str)
        .or_else(|| piston_facing(tags))?;
    let sticky = props.get("type").is_some_and(|v| v == "sticky");
    let head_props: Props = [
        ("facing".to_owned(), facing.to_owned()),
        ("short".to_owned(), "false".to_owned()),
        (
            "type".to_owned(),
            if sticky { "sticky" } else { "normal" }.to_owned(),
        ),
    ]
    .into_iter()
    .collect();
    let head = assets.resolve_model(
        "minecraft:piston_head",
        &head_props,
        &format!("moving_piston:{facing}:{}", head_props["type"]),
    )?;
    let mut elements = head.elements.clone();
    let (dx, dy, dz) = match facing {
        "down" => (0.0, -1.0, 0.0),
        "up" => (0.0, 1.0, 0.0),
        "north" => (0.0, 0.0, -1.0),
        "south" => (0.0, 0.0, 1.0),
        "west" => (-1.0, 0.0, 0.0),
        _ => (1.0, 0.0, 0.0),
    };
    if let Some(state) = tags.get("blockState").and_then(NbtValue::as_compound)
        && let Some(name) = state.get("Name").and_then(NbtValue::as_str)
        && !crate::assets::is_air_or_invisible(crate::assets::short_block_name(name))
    {
        let moved_props: Props = state
            .get("Properties")
            .and_then(NbtValue::as_compound)
            .map(|properties| {
                properties
                    .iter()
                    .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned())))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(moved) = assets.resolve_model(
            name,
            &moved_props,
            &format!("moving_piston_moved:{name}{moved_props:?}"),
        ) {
            let pose = Affine3x4::translation(dx, dy, dz);
            let inverse = pose.invert().expect("piston moved-block transform");
            elements.extend(moved.elements.iter().cloned().map(|mut part| {
                part.has_rot = true;
                part.inv_mat = part.inv_mat.mul(&inverse);
                part.fwd_rot = Affine3x4::normal_matrix_from_inverse(&part.inv_mat);
                part.bounds = part.bounds.transform(&pose);
                part
            }));
        }
    }
    Some(elements)
}
