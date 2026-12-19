//! Static item frames, paintings and armor stands.
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::sync::Arc;

use rustc_hash::FxHashMap;
use serde::Deserialize;

use crate::assets::{
    AssetPack, BakedElement, BakedFace, BakedModel, FACE_SOUTH, TexImage, Texel, split_ns,
};
use crate::math::{Aabb, Affine3x4};
use crate::nbt::NbtValue;

type Tags = FxHashMap<String, NbtValue>;

pub(crate) struct Decoration {
    pub model: BakedModel,
    pub transform: Affine3x4,
    pub missing_painting_texture: bool,
    pub unresolved_armor_stand_items: usize,
}

impl Decoration {
    pub(crate) fn bake(kind: &str, tags: &Tags, assets: Option<&AssetPack>) -> Option<Self> {
        let (elements, transform, missing_painting_texture, unresolved_armor_stand_items) =
            match kind {
                "item_frame" | "glow_item_frame" => {
                    let facing = tags.get("Facing")?.as_i32()?;
                    let transform = attachment(tags, facing)?;
                    (
                        frame(tags, assets, kind == "glow_item_frame"),
                        transform,
                        false,
                        0,
                    )
                }
                "painting" => {
                    let facing = tags.get("facing")?.as_i32()?;
                    let direction = [3, 4, 2, 5].get(usize::try_from(facing).ok()?)?;
                    let transform = attachment(tags, *direction)?;
                    let (canvas, [width, height], missing) = painting(tags, assets)?;
                    // TileX/Y/Z refer to the lower-left anchor for even dimensions.
                    let offset = |size| if size % 2 == 0 { 0.5 } else { 0.0 };
                    let transform = if tile(tags).is_some() {
                        transform.mul(&Affine3x4::translation(offset(width), offset(height), 0.0))
                    } else {
                        transform
                    };
                    (vec![canvas], transform, missing, 0)
                }
                "armor_stand" => {
                    if flag(tags, "Invisible") {
                        return None;
                    }
                    let [x, y, z] = numbers(tags.get("Pos"))?;
                    let yaw = tags
                        .get("Rotation")
                        .and_then(NbtValue::as_list)
                        .and_then(|values| values.first())
                        .and_then(NbtValue::as_f64)
                        .filter(|a| a.is_finite())
                        .unwrap_or(0.0);
                    let transform = Affine3x4::translation(x, y, z).mul(
                        &Affine3x4::from_axis_angle(0.0, 1.0, 0.0, -yaw.to_radians()),
                    );
                    let (body, unresolved) = stand(tags, assets);
                    (body, transform, false, unresolved)
                }
                _ => return None,
            };
        if elements.is_empty() {
            return None;
        }
        let (x, y, z) = transform.apply_point(0.0, 0.0, 0.0);
        if ![x, y, z]
            .iter()
            .all(|v| (-30_000_000.0..=30_000_000.0).contains(v))
        {
            return None;
        }
        Some(Self {
            model: BakedModel {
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
            },
            transform,
            missing_painting_texture,
            unresolved_armor_stand_items,
        })
    }
}

fn numbers(value: Option<&NbtValue>) -> Option<[f64; 3]> {
    let [x, y, z] = value?.as_list()? else {
        return None;
    };
    Some([x.as_f64()?, y.as_f64()?, z.as_f64()?])
}

fn tile(tags: &Tags) -> Option<[f64; 3]> {
    Some([
        f64::from(tags.get("TileX")?.as_i32()?),
        f64::from(tags.get("TileY")?.as_i32()?),
        f64::from(tags.get("TileZ")?.as_i32()?),
    ])
}

fn attachment(tags: &Tags, facing: i32) -> Option<Affine3x4> {
    let orientation = match facing {
        0 => Affine3x4::from_axis_angle(1.0, 0.0, 0.0, FRAC_PI_2),
        1 => Affine3x4::from_axis_angle(1.0, 0.0, 0.0, -FRAC_PI_2),
        2 => Affine3x4::from_axis_angle(0.0, 1.0, 0.0, PI),
        3 => Affine3x4::IDENTITY,
        4 => Affine3x4::from_axis_angle(0.0, 1.0, 0.0, -FRAC_PI_2),
        5 => Affine3x4::from_axis_angle(0.0, 1.0, 0.0, FRAC_PI_2),
        _ => return None,
    };
    if let Some([x, y, z]) = tile(tags) {
        return Some(
            Affine3x4::translation(x + 0.5, y + 0.5, z + 0.5)
                .mul(&orientation)
                .mul(&Affine3x4::translation(0.0, 0.0, -15.0 / 32.0)),
        );
    }
    let [x, y, z] = numbers(tags.get("Pos"))?;
    Some(Affine3x4::translation(x, y, z).mul(&orientation))
}

fn flag(tags: &Tags, name: &str) -> bool {
    tags.get(name)
        .and_then(NbtValue::as_i32)
        .is_some_and(|n| n != 0)
}

fn solid([r, g, b]: [u8; 3]) -> Arc<TexImage> {
    Arc::new(TexImage {
        mips: Default::default(),
        w: 1,
        h: 1,
        pix: vec![Texel { r, g, b, a: 255 }],
        has_transparent: false,
        has_translucent: false,
    })
}

fn material(tex: Arc<TexImage>) -> BakedFace {
    BakedFace {
        present: true,
        translucent: tex.has_translucent,
        tex: Some(tex),
        ..Default::default()
    }
}

fn cuboid(bounds: Aabb, face: BakedFace, transform: Affine3x4) -> BakedElement {
    let inv = transform.invert().expect("rigid decoration part transform");
    BakedElement {
        box_aabb: bounds,
        faces: std::array::from_fn(|_| face.clone()),
        has_rot: transform.0 != Affine3x4::IDENTITY.0,
        inv_mat: inv,
        fwd_rot: Affine3x4::normal_matrix_from_inverse(&inv),
        bounds: bounds.transform(&transform),
        single_sided: false,
    }
}

fn frame(tags: &Tags, assets: Option<&AssetPack>, glowing: bool) -> Vec<BakedElement> {
    let item = tags
        .get("Item")
        .and_then(NbtValue::as_compound)
        .and_then(|item| item.get("id"))
        .and_then(NbtValue::as_str);
    let is_map = matches!(item, Some("minecraft:filled_map" | "filled_map"));
    let hidden = flag(tags, "Invisible");
    let mut elements = Vec::new();
    if !hidden {
        let id = if glowing {
            "minecraft:glow_item_frame"
        } else {
            "minecraft:item_frame"
        };
        let props = BTreeMap::from([("map".to_owned(), is_map.to_string())]);
        let cached_key = format!("{id}[map={is_map}]");
        if let Some(model) = assets.and_then(|pack| pack.resolve_model(id, &props, &cached_key)) {
            let transform = Affine3x4::from_axis_angle(0.0, 1.0, 0.0, PI)
                .mul(&Affine3x4::translation(-0.5, -0.5, -31.0 / 32.0));
            elements.extend(model.elements.iter().cloned().map(|mut part| {
                let inv = part
                    .inv_mat
                    .mul(&transform.invert().expect("rigid frame transform"));
                part.has_rot = true;
                part.inv_mat = inv;
                part.fwd_rot = Affine3x4::normal_matrix_from_inverse(&inv);
                part.bounds = part.bounds.transform(&transform);
                part
            }));
        } else {
            let edge = if is_map { 0.5 } else { 0.375 };
            let border = material(solid([185, 148, 91]));
            let backing = if glowing { [131, 94, 55] } else { [88, 60, 36] };
            elements.push(cuboid(
                Aabb::new(-edge, -edge, -0.030, edge, edge, 0.0),
                material(solid(backing)),
                Affine3x4::IDENTITY,
            ));
            for (x0, y0, x1, y1) in [
                (-edge, -edge, -edge + 0.06, edge),
                (edge - 0.06, -edge, edge, edge),
                (-edge, -edge, edge, -edge + 0.06),
                (-edge, edge - 0.06, edge, edge),
            ] {
                elements.push(cuboid(
                    Aabb::new(x0, y0, -0.030, x1, y1, 0.030),
                    border.clone(),
                    Affine3x4::IDENTITY,
                ));
            }
        }
    }
    if let Some(id) = item {
        let (ns, path) = split_ns(id);
        let tex = assets
            .and_then(|pack| {
                pack.texture(&format!("{ns}:item/{path}")).or_else(|| {
                    pack.resolve_item(id)?
                        .model
                        .elements
                        .iter()
                        .flat_map(|part| part.faces.iter())
                        .find_map(|face| face.tex.clone())
                })
            })
            .unwrap_or_else(|| {
                solid(if is_map {
                    [207, 184, 128]
                } else {
                    [155, 142, 107]
                })
            });
        // Workshop packages omit saved map pixels. Show the filled-map item sprite.
        let angle = tags
            .get("ItemRotation")
            .and_then(NbtValue::as_i32)
            .unwrap_or(0)
            .rem_euclid(8);
        let angle = if is_map { (angle % 4) * 2 } else { angle };
        let rotate = Affine3x4::from_axis_angle(0.0, 0.0, 1.0, -f64::from(angle) * FRAC_PI_4);
        let half = if is_map { 0.46 } else { 0.24 };
        let mut front = material(tex);
        front.emissive = glowing;
        front.shade = false;
        let mut item = cuboid(
            Aabb::new(-half, -half, 0.039, half, half, 0.040),
            BakedFace::default(),
            rotate,
        );
        item.faces[FACE_SOUTH] = front;
        item.single_sided = true;
        elements.push(item);
    }
    elements
}

#[derive(Deserialize)]
struct PaintingVariant {
    asset_id: String,
    width: i32,
    height: i32,
}

fn painting(tags: &Tags, assets: Option<&AssetPack>) -> Option<(BakedElement, [i32; 2], bool)> {
    let variant = tags.get("variant")?;
    let (asset, dimensions) = if let Some(variant) = variant.as_str() {
        let (ns, path) = split_ns(variant);
        let definition: Option<PaintingVariant> = assets
            .and_then(|pack| pack.read_file(&format!("data/{ns}/painting_variant/{path}.json")))
            .and_then(|raw| serde_json::from_slice(&raw).ok());
        match definition {
            Some(def) => (def.asset_id, Some([def.width, def.height])),
            None => (
                variant.to_owned(),
                (ns == "minecraft")
                    .then(|| vanilla_painting_size(path))
                    .flatten(),
            ),
        }
    } else {
        let data = variant.as_compound()?;
        (
            data.get("asset_id")?.as_str()?.to_owned(),
            Some([data.get("width")?.as_i32()?, data.get("height")?.as_i32()?]),
        )
    };
    let (ns, path) = split_ns(&asset);
    let tex = assets.and_then(|pack| pack.texture(&format!("{ns}:painting/{path}")));
    let [w, h] = dimensions
        .or_else(|| {
            tex.as_ref()
                .map(|t| [(t.w / 16).max(1) as i32, (t.h / 16).max(1) as i32])
        })
        .unwrap_or([1, 1]);
    if !(1..=16).contains(&w) || !(1..=16).contains(&h) {
        return None;
    }
    let back = assets
        .and_then(|pack| pack.texture("minecraft:painting/back"))
        .unwrap_or_else(|| solid([137, 101, 68]));
    let (half_w, half_h) = (f64::from(w) * 0.5, f64::from(h) * 0.5);
    let mut panel = cuboid(
        Aabb::new(-half_w, -half_h, -0.030, half_w, half_h, 0.03125),
        material(back),
        Affine3x4::IDENTITY,
    );
    let missing = tex.is_none();
    if let Some(tex) = tex {
        panel.faces[FACE_SOUTH] = material(tex);
    }
    Some((panel, [w, h], missing))
}

fn vanilla_painting_size(name: &str) -> Option<[i32; 2]> {
    Some(match name {
        "alban" | "aztec" | "aztec2" | "bomb" | "kebab" | "meditative" | "plant" | "wasteland" => {
            [1, 1]
        }
        "graham" | "prairie_ride" | "wanderer" => [1, 2],
        "courbet" | "creebet" | "pool" | "sea" | "sunset" => [2, 1],
        "baroque" | "bust" | "earth" | "fire" | "humble" | "match" | "skull_and_roses"
        | "stage" | "void" | "water" | "wind" | "wither" => [2, 2],
        "bouquet" | "cavebird" | "cotan" | "endboss" | "fern" | "owlemons" | "sunflowers"
        | "tides" => [3, 3],
        "backyard" | "pond" => [3, 4],
        "changing" | "fighters" | "finding" | "lowmist" | "passage" => [4, 2],
        "donkey_kong" | "skeleton" => [4, 3],
        "burning_skull" | "orb" | "pigscene" | "pointer" | "unpacked" => [4, 4],
        _ => return None,
    })
}

fn stand(tags: &Tags, assets: Option<&AssetPack>) -> (Vec<BakedElement>, usize) {
    let wood = material(
        assets
            .and_then(|pack| pack.texture("minecraft:block/oak_planks"))
            .unwrap_or_else(|| solid([170, 132, 83])),
    );
    let pose = tags.get("Pose").and_then(NbtValue::as_compound);
    let scale = if flag(tags, "Small") { 0.5 } else { 1.0 };
    let mut parts = Vec::new();
    // (part, transform, from, to) for the armor overlays below.
    let mut placed: Vec<(&'static str, Affine3x4, [f64; 3], [f64; 3])> = Vec::new();
    let mut add =
        |name: &'static str, pivot: [f64; 3], from: [f64; 3], to: [f64; 3], face: BakedFace| {
            let transform = limb_transform(pose, name, pivot, scale);
            let (from, to) = (
                [from[0] * scale, from[1] * scale, from[2] * scale],
                [to[0] * scale, to[1] * scale, to[2] * scale],
            );
            placed.push((name, transform, from, to));
            parts.push(cuboid(
                Aabb::new(from[0], from[1], from[2], to[0], to[1], to[2]),
                face,
                transform,
            ));
        };
    add(
        "Head",
        [0.0, 1.43, 0.0],
        [-0.063, 0.0, -0.063],
        [0.063, 0.44, 0.063],
        wood.clone(),
    );
    for x in [-0.125, 0.125] {
        add(
            "Body",
            [0.0, 1.5, 0.0],
            [x - 0.063, -0.625, -0.063],
            [x + 0.063, -0.188, 0.063],
            wood.clone(),
        );
    }
    for (bottom, top) in [(-0.188, 0.0), (-0.75, -0.625)] {
        add(
            "Body",
            [0.0, 1.5, 0.0],
            [-0.375, bottom, -0.094],
            [0.375, top, 0.094],
            wood.clone(),
        );
    }
    for (arm, leg, sign) in [("LeftArm", "LeftLeg", 1.0), ("RightArm", "RightLeg", -1.0)] {
        if flag(tags, "ShowArms") {
            add(
                arm,
                [sign * 0.37, 1.375, 0.0],
                [-0.063, -0.625, -0.063],
                [0.063, 0.125, 0.063],
                wood.clone(),
            );
        }
        add(
            leg,
            [sign * 0.119, 0.75, 0.0],
            [-0.063, -0.688, -0.063],
            [0.063, 0.0, 0.063],
            wood.clone(),
        );
    }
    if !flag(tags, "NoBasePlate") {
        let stone = material(
            assets
                .and_then(|pack| pack.texture("minecraft:block/smooth_stone"))
                .unwrap_or_else(|| solid([148, 145, 139])),
        );
        add(
            "",
            [0.0; 3],
            [-0.375, 0.0, -0.375],
            [0.375, 0.063, 0.375],
            stone,
        );
    }
    let unresolved = dress_stand(tags, assets, scale, &placed, &mut parts);
    (parts, unresolved)
}

/// Rotation of one stand limb about its pivot, from the `Pose` entry or the
/// vanilla rest pose. Used for the wood boxes and, separately, for held items
/// (which render even when `ShowArms` hides the arms).
fn limb_transform(
    pose: Option<&FxHashMap<String, NbtValue>>,
    name: &str,
    pivot: [f64; 3],
    scale: f64,
) -> Affine3x4 {
    let [x, y, z] = pose
        .and_then(|p| numbers(p.get(name)))
        .filter(|angles| angles.iter().all(|a| a.is_finite()))
        .unwrap_or(match name {
            "LeftArm" => [-10.0, 0.0, -10.0],
            "RightArm" => [-15.0, 0.0, 10.0],
            "LeftLeg" => [-1.0, 0.0, -1.0],
            "RightLeg" => [1.0, 0.0, 1.0],
            _ => [0.0; 3],
        });
    Affine3x4::translation(pivot[0] * scale, pivot[1] * scale, pivot[2] * scale)
        .mul(&Affine3x4::from_axis_angle(0.0, 0.0, 1.0, -z.to_radians()))
        .mul(&Affine3x4::from_axis_angle(0.0, 1.0, 0.0, -y.to_radians()))
        .mul(&Affine3x4::from_axis_angle(1.0, 0.0, 0.0, x.to_radians()))
}

/// One armor-stand equipment stack: the 1.21 `equipment` compound first, then
/// the legacy `ArmorItems` / `HandItems` lists.
fn stand_stack<'a>(tags: &'a Tags, slot: &str) -> Option<&'a FxHashMap<String, NbtValue>> {
    if let Some(stack) = tags
        .get("equipment")
        .and_then(NbtValue::as_compound)
        .and_then(|equipment| equipment.get(slot))
        .and_then(NbtValue::as_compound)
    {
        return Some(stack);
    }
    let (list, index) = match slot {
        "feet" => ("ArmorItems", 0),
        "legs" => ("ArmorItems", 1),
        "chest" => ("ArmorItems", 2),
        "head" => ("ArmorItems", 3),
        "mainhand" => ("HandItems", 0),
        "offhand" => ("HandItems", 1),
        _ => return None,
    };
    tags.get(list)
        .and_then(NbtValue::as_list)?
        .get(index)?
        .as_compound()
}

fn stack_id(stack: &FxHashMap<String, NbtValue>) -> Option<&str> {
    let id = stack.get("id")?.as_str()?;
    if id == "minecraft:air" || id == "air" || id.is_empty() {
        return None;
    }
    Some(id)
}

/// `(namespace, material)`: leggings sample `*_layer_2`, everything else
/// `*_layer_1` (chosen by slot). Non-armor items (pumpkin helmets, ...) return
/// `None`.
fn armor_material(item_id: &str) -> Option<(&str, &str)> {
    let (ns, path) = split_ns(item_id);
    if let Some(material) = path.strip_suffix("_leggings") {
        Some((ns, material))
    } else if let Some(material) = path
        .strip_suffix("_helmet")
        .or_else(|| path.strip_suffix("_chestplate"))
        .or_else(|| path.strip_suffix("_boots"))
    {
        Some((ns, material))
    } else {
        None
    }
}

/// Draws equipped armor and held items onto the wooden body. Armor samples the
/// `models/armor` layer textures with the same approximate box UVs as the
/// other entity boxes; non-armor gear and hand items use their item models.
/// Returns the number of equipped stacks that could be drawn neither way.
fn dress_stand(
    tags: &Tags,
    assets: Option<&AssetPack>,
    scale: f64,
    placed: &[(&'static str, Affine3x4, [f64; 3], [f64; 3])],
    parts: &mut Vec<BakedElement>,
) -> usize {
    let mut unresolved = 0;
    let overlay = |parts: &mut Vec<BakedElement>, wanted: &str, tex: &std::sync::Arc<TexImage>| {
        let face = material(tex.clone());
        for (name, transform, from, to) in placed {
            if *name == wanted {
                let pad = 0.015;
                parts.push(cuboid(
                    Aabb::new(
                        from[0] - pad,
                        from[1] - pad,
                        from[2] - pad,
                        to[0] + pad,
                        to[1] + pad,
                        to[2] + pad,
                    ),
                    face.clone(),
                    *transform,
                ));
            }
        }
    };
    // Stand-local anchors for non-armor gear minis (head follows its pose).
    let head_top = placed
        .iter()
        .find(|(name, _, _, _)| *name == "Head")
        .map(|(_, transform, _, _)| transform.mul(&Affine3x4::translation(0.0, 0.52, 0.0)))
        .unwrap_or_else(|| Affine3x4::translation(0.0, 1.9 * scale, 0.0));
    let torso = [
        ("chest", Affine3x4::translation(0.0, 1.1 * scale, 0.0), 0.5),
        ("legs", Affine3x4::translation(0.0, 0.45 * scale, 0.0), 0.5),
        ("feet", Affine3x4::translation(0.0, 0.12 * scale, 0.0), 0.4),
    ];
    for (slot, layer) in [("head", 1), ("chest", 1), ("legs", 2), ("feet", 1)] {
        let Some(stack) = stand_stack(tags, slot) else {
            continue;
        };
        let Some(id) = stack_id(stack) else { continue };
        let armor_tex = armor_material(id).and_then(|(ns, material)| {
            assets?.texture(&format!("{ns}:models/armor/{material}_layer_{layer}"))
        });
        if let Some(tex) = armor_tex {
            let targets: &[&str] = match slot {
                "head" => &["Head"],
                "chest" => &["Body"],
                "legs" | "feet" => &["LeftLeg", "RightLeg"],
                _ => &[],
            };
            for target in targets {
                overlay(parts, target, &tex);
            }
            continue;
        }
        let (anchor, size) = if slot == "head" {
            (head_top, 0.6)
        } else {
            let (_, at, size) = torso
                .iter()
                .find(|(name, _, _)| *name == slot)
                .expect("armor torso anchor");
            (*at, *size)
        };
        match assets.and_then(|pack| pack.resolve_item_stack(id, None, stack).baked) {
            Some(item) => place_item(parts, &item, anchor, size),
            None => unresolved += 1,
        }
    }
    for (slot, arm, pivot) in [
        ("mainhand", "RightArm", [-0.37, 1.375, 0.0]),
        ("offhand", "LeftArm", [0.37, 1.375, 0.0]),
    ] {
        let Some(stack) = stand_stack(tags, slot) else {
            continue;
        };
        let Some(id) = stack_id(stack) else { continue };
        match assets.and_then(|pack| pack.resolve_item_stack(id, None, stack).baked) {
            Some(item) => {
                let pose = tags.get("Pose").and_then(NbtValue::as_compound);
                let at = limb_transform(pose, arm, pivot, scale)
                    .mul(&Affine3x4::translation(0.0, -0.7, 0.0));
                place_item(parts, &item, at, 0.5);
            }
            None => unresolved += 1,
        }
    }
    unresolved
}

/// One item miniature centered on `at`: the baked item model scaled down like
/// the campfire toppings.
fn place_item(
    parts: &mut Vec<BakedElement>,
    item: &crate::assets::BakedItem,
    at: Affine3x4,
    size: f64,
) {
    let pose = at
        .mul(&Affine3x4::scale(size, size, size))
        .mul(&Affine3x4::translation(-0.5, -0.5, -0.5));
    let inverse = pose.invert().expect("armor stand item transform");
    parts.extend(item.model.elements.iter().cloned().map(|mut part| {
        part.has_rot = true;
        part.inv_mat = part.inv_mat.mul(&inverse);
        part.fwd_rot = Affine3x4::normal_matrix_from_inverse(&part.inv_mat);
        part.bounds = part.bounds.transform(&pose);
        part
    }));
}
