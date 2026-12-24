use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mc_render::assets::{AssetPack, Mips, TexImage, Texel, decode_png};
use mc_render::bedrock::{
    BedrockAnimationSet, BedrockModel, BedrockPose, BedrockPoseOverrides, is_default_additive_clip,
};
use mc_render::math::Affine3x4;
use mc_render::player::{
    ArmorRig, HumanoidSlot, PassengerStance, PlayerAnimationSet, PlayerPose, PlayerRig,
    VanillaStance, Wearable, default_steve_skin, evaluate_passenger_pose, evaluate_player_pose,
    evaluate_player_pose_with_stance, fp_from_humanoid_world, parse_hex_tint, tint_texture,
};
use mc_render::preview::{
    BgMode, CharacterAppearance, CharacterRenderConfig, CharacterView, FrameScratch,
    ItemRenderConfig, ItemRenderMesh, ItemView, MeshRenderer, PassengerSpec, PlayerRenderAssets,
    SceneBlueprint, ViewScratch, WeaponAssembly, WeaponAttachment, WeaponRenderConfig, WeaponView,
    build_block_preview_scene, build_scene_blueprint, encode_rgb_png, encode_rgba_png,
    load_blueprint_entities, render_character_sheet, render_item_sheet, render_scene_contact_sheet,
    render_scene_frame_with_entities, render_weapon_contact_sheet, render_weapon_filmstrip,
    render_weapon_scenario_sheet, render_weapon_video,
};
use mc_render::renderer::{Backdrop, Camera, render_rgb_with_backdrop};
use mc_render::sky::Environment;
use mc_render::tacz::{
    GunDataParams, GunState, ScenarioTimeline, WeaponScenario, merge_default_animations,
};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("mc_render_{prefix}_{}_{}", std::process::id(), id));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write_file(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn solid_png_bytes(w: u32, h: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
    for _ in 0..(w * h) {
        rgb.extend_from_slice(&[r, g, b]);
    }
    encode_rgb_png(w, h, &rgb).unwrap()
}

fn make_zip_bytes(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for &(name, data) in files {
            zw.start_file(name, opts).unwrap();
            zw.write_all(data).unwrap();
        }
        zw.finish().unwrap();
    }
    cursor.into_inner()
}

fn decode_png_info(bytes: &[u8]) -> (u32, u32, png::ColorType, Vec<u8>) {
    let mut dec = png::Decoder::new(bytes);
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().unwrap();
    let (w, h) = reader.info().size();
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (w, h, info.color_type, buf)
}

#[test]
fn asset_layer_dir_override_precedence_and_path_traversal_rejection() {
    let tmp = TempDir::new("layered_assets");
    let dir_a = tmp.path().join("layer_a");
    let dir_b = tmp.path().join("layer_b");
    std::fs::create_dir_all(dir_a.join("assets/minecraft/textures/block")).unwrap();
    std::fs::create_dir_all(dir_b.join("assets/minecraft/textures/block")).unwrap();

    std::fs::write(tmp.path().join("secret.txt"), b"outside").unwrap();
    std::fs::write(
        dir_a.join("assets/minecraft/textures/block/a.txt"),
        b"from_a",
    )
    .unwrap();
    std::fs::write(
        dir_a.join("assets/minecraft/textures/block/shared.txt"),
        b"from_a",
    )
    .unwrap();
    std::fs::write(
        dir_b.join("assets/minecraft/textures/block/shared.txt"),
        b"from_b",
    )
    .unwrap();

    let zip_bytes = make_zip_bytes(&[
        ("assets/minecraft/textures/block/zip_only.txt", b"from_zip"),
        ("assets/minecraft/textures/block/a.txt", b"from_zip"),
        ("assets/minecraft/textures/block/shared.txt", b"from_zip"),
    ]);

    let pack =
        AssetPack::from_bytes_with_dirs(Some(zip_bytes), &[dir_a.clone(), dir_b.clone()]).unwrap();

    assert_eq!(
        pack.read_asset("assets/minecraft/textures/block/shared.txt")
            .as_deref(),
        Some(&b"from_b"[..])
    );
    assert_eq!(
        pack.read_asset("assets/minecraft/textures/block/a.txt")
            .as_deref(),
        Some(&b"from_a"[..])
    );
    assert_eq!(
        pack.read_asset("assets/minecraft/textures/block/zip_only.txt")
            .as_deref(),
        Some(&b"from_zip"[..])
    );

    assert!(pack.read_asset("../secret.txt").is_none());
    assert!(pack.read_asset("assets/../../secret.txt").is_none());
    assert!(pack.read_asset("/etc/passwd").is_none());
    assert!(
        pack.read_asset(r"assets\minecraft\textures\block\a.txt")
            .is_none()
    );
    assert!(
        pack.read_asset("./assets/minecraft/textures/block/a.txt")
            .is_none()
    );

    let dir_only = AssetPack::open_layered(None, &[dir_a]).unwrap();
    assert_eq!(
        dir_only
            .read_asset("assets/minecraft/textures/block/a.txt")
            .as_deref(),
        Some(&b"from_a"[..])
    );
    assert!(dir_only.read_asset("../secret.txt").is_none());
}

fn create_test_block_pack(tmp: &TempDir) -> PathBuf {
    let dir = tmp.path().join("pack");
    let red_png = solid_png_bytes(16, 16, 220, 32, 32);
    let blue_png = solid_png_bytes(16, 16, 32, 80, 225);
    let green_png = solid_png_bytes(16, 16, 40, 200, 70);

    let bs_red = r#"{"variants":{"":{"model":"testmod:block/red_cube"}}}"#;
    let bs_multi = r#"{
        "variants": {
            "facing=north": {"model": "testmod:block/red_cube"},
            "facing=south": {"model": "testmod:block/blue_cube"},
            "facing=east": {"model": "testmod:block/green_cube"},
            "facing=west": {"model": "testmod:block/red_cube", "y": 90}
        }
    }"#;
    let model_red = r##"{
        "elements": [{
            "from": [0, 0, 0], "to": [16, 16, 16],
            "faces": {
                "north": {"texture": "#all"}, "south": {"texture": "#all"},
                "east": {"texture": "#all"}, "west": {"texture": "#all"},
                "up": {"texture": "#all"}, "down": {"texture": "#all"}
            }
        }],
        "textures": {"all": "testmod:block/red"}
    }"##;
    let model_blue = model_red.replace("testmod:block/red", "testmod:block/blue");
    let model_green = model_red.replace("testmod:block/red", "testmod:block/green");

    let write = |rel: &str, data: &[u8]| {
        let p = dir.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, data).unwrap();
    };
    write("assets/testmod/textures/block/red.png", &red_png);
    write("assets/testmod/textures/block/blue.png", &blue_png);
    write("assets/testmod/textures/block/green.png", &green_png);
    write(
        "assets/testmod/blockstates/red_cube.json",
        bs_red.as_bytes(),
    );
    write(
        "assets/testmod/blockstates/multi_cube.json",
        bs_multi.as_bytes(),
    );
    write(
        "assets/testmod/models/block/red_cube.json",
        model_red.as_bytes(),
    );
    write(
        "assets/testmod/models/block/blue_cube.json",
        model_blue.as_bytes(),
    );
    write(
        "assets/testmod/models/block/green_cube.json",
        model_green.as_bytes(),
    );
    dir
}

#[test]
fn preview_block_and_scene_render_expected_colors_and_variants() {
    let tmp = TempDir::new("preview_block_scene");
    let pack_dir = create_test_block_pack(&tmp);
    let assets = AssetPack::open_dir(&pack_dir).unwrap();

    let (scene, bounds) =
        build_block_preview_scene(Some(&assets), "testmod:red_cube", false, true).unwrap();
    let (w, h, sheet_rgb) =
        render_scene_contact_sheet(&scene, Some(&assets), bounds, 128, 128, Backdrop::Studio);
    assert_eq!(w, 2 * 128 + 3 * 2);
    assert_eq!(h, 2 * 128 + 3 * 2);
    let red_pixels = sheet_rgb
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|px| px[0] > 140 && px[1] < 80 && px[2] < 80)
        .count();
    assert!(
        red_pixels > 400,
        "expected red block pixels, got {red_pixels}"
    );

    let variants = assets.blockstate_variants("testmod:multi_cube", 16);
    assert_eq!(variants.len(), 4);
    let (vscene, vbounds) =
        build_block_preview_scene(Some(&assets), "testmod:multi_cube", true, false).unwrap();
    assert!(vbounds.max_x >= 2.9 && vbounds.max_z >= 2.9);
    let (_, _, vrgb) =
        render_scene_contact_sheet(&vscene, Some(&assets), vbounds, 128, 128, Backdrop::Studio);
    let has_blue = vrgb
        .as_chunks::<3>()
        .0
        .iter()
        .any(|px| px[2] > 140 && px[0] < 80 && px[1] < 110);
    let has_green = vrgb
        .as_chunks::<3>()
        .0
        .iter()
        .any(|px| px[1] > 130 && px[0] < 80 && px[2] < 100);
    assert!(
        has_blue && has_green,
        "expected variant colors in contact sheet"
    );

    let bp: SceneBlueprint = serde_json::from_str(
        r#"{
            "blocks": [
                {"x": 0, "y": 1, "z": 0, "id": "testmod:multi_cube", "props": {"facing": "south"}}
            ],
            "palette": {
                "R": "testmod:red_cube",
                "G": "testmod:multi_cube[facing=east]"
            },
            "layers": [
                ["RG", "GR"]
            ],
            "floor": {"size": 4, "id": "testmod:red_cube"},
            "scaleRef": false
        }"#,
    )
    .unwrap();
    let (bp_scene, bp_bounds) = build_scene_blueprint(Some(&assets), &bp, false).unwrap();
    let (_, bp_rgb) = render_rgb_with_backdrop(
        &bp_scene,
        Some(&assets),
        Camera {
            x: 3.5,
            y: 3.0,
            z: 3.5,
            yaw: 135.0,
            pitch: 28.0,
            fov: 45.0,
            width: 160,
            height: 120,
            night_vision: false,
            view_distance: Some(16),
        },
        Environment::default(),
        Backdrop::Studio,
    );
    assert_eq!(bp_rgb.len(), 160 * 120 * 3);
    assert!(bp_bounds.max_y >= 1.9);
    let bp_has_blue = bp_rgb
        .as_chunks::<3>()
        .0
        .iter()
        .any(|px| px[2] > 140 && px[0] < 80);
    let bp_has_green = bp_rgb
        .as_chunks::<3>()
        .0
        .iter()
        .any(|px| px[1] > 130 && px[0] < 80);
    assert!(bp_has_blue && bp_has_green);
}

#[test]
fn bedrock_110_and_112_box_and_per_face_uv_and_asymmetric_handedness() {
    let geo_110 = br#"{
        "format_version": "1.10.0",
        "geometry.lshape": {
            "texturewidth": 64,
            "textureheight": 64,
            "bones": [
                {
                    "name": "root",
                    "pivot": [0, 0, 0],
                    "cubes": [
                        {"origin": [-2, 0, -8], "size": [4, 4, 16], "uv": [0, 0]},
                        {"origin": [-10, 0, -8], "size": [8, 4, 4], "uv": [0, 20]}
                    ],
                    "locators": {
                        "muzzle": [0, 2, -8]
                    }
                }
            ]
        }
    }"#;
    let m110 = BedrockModel::parse(geo_110, None).unwrap();
    assert_eq!(m110.identifier, "geometry.lshape");
    assert_eq!(m110.total_cubes, 2);
    assert_eq!(m110.total_quads, 12);

    let mut pose = BedrockPose::default();
    m110.evaluate_pose(None, 0.0, &mut pose);
    let bounds = m110.bounds(&pose, &Affine3x4::IDENTITY).unwrap();
    assert!((bounds.min_x - (-2.0 / 16.0)).abs() < 1e-4);
    assert!((bounds.max_x - (10.0 / 16.0)).abs() < 1e-4);
    assert!((bounds.min_z - (-8.0 / 16.0)).abs() < 1e-4);
    assert!((bounds.max_z - (8.0 / 16.0)).abs() < 1e-4);

    let mut tex_pix = vec![
        Texel {
            r: 40,
            g: 40,
            b: 220,
            a: 255
        };
        64 * 64
    ];
    for y in 20..40 {
        for x in 0..32 {
            tex_pix[y * 64 + x] = Texel {
                r: 230,
                g: 30,
                b: 30,
                a: 255,
            };
        }
    }
    let tex = Arc::new(TexImage {
        w: 64,
        h: 64,
        pix: tex_pix,
        has_transparent: false,
        has_translucent: false,
        mips: Mips::default(),
    });
    let asm = WeaponAssembly {
        model: m110,
        texture: tex,
        attachments: Vec::new(),
    };
    let mut scratch = FrameScratch::new(160, 120, 1, BgMode::Dark);
    let mut rgb = Vec::new();
    let (yaw, pitch, fov, _) = WeaponView::Back.angles_fov_label();
    MeshRenderer::render_frame_rgb(
        &asm,
        None,
        0.0,
        bounds,
        yaw,
        pitch,
        fov,
        160,
        120,
        &mut scratch,
        &mut rgb,
    );

    let mut red_x_sum = 0usize;
    let mut red_count = 0usize;
    let mut blue_x_sum = 0usize;
    let mut blue_count = 0usize;
    for py in 0..120usize {
        for px in 0..160usize {
            let o = (py * 160 + px) * 3;
            let (r, g, b) = (rgb[o], rgb[o + 1], rgb[o + 2]);
            if r > 120 && b < 70 && g < 70 {
                red_x_sum += px;
                red_count += 1;
            } else if b > 120 && r < 70 && g < 70 {
                blue_x_sum += px;
                blue_count += 1;
            }
        }
    }
    assert!(red_count > 50 && blue_count > 50);
    let red_cx = red_x_sum as f64 / red_count as f64;
    let blue_cx = blue_x_sum as f64 / blue_count as f64;
    assert!(
        red_cx > blue_cx,
        "from rear looking toward -Z, +X red arm must appear on the right (red_cx={red_cx}, blue_cx={blue_cx})"
    );

    let geo_112 = br#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [
            {
                "description": {
                    "identifier": "geometry.perface",
                    "texture_width": 32,
                    "texture_height": 32
                },
                "bones": [
                    {
                        "name": "body",
                        "pivot": [0, 0, 0],
                        "cubes": [
                            {
                                "origin": [-4, 0, -4],
                                "size": [8, 8, 8],
                                "uv": {
                                    "north": {"uv": [0, 0], "uv_size": [8, 8], "uv_rotation": 90},
                                    "south": {"uv": [8, 0], "uv_size": [8, 8]},
                                    "up": {"uv": [0, 8], "uv_size": [8, 8]}
                                }
                            }
                        ]
                    }
                ]
            }
        ]
    }"#;
    let m112 = BedrockModel::parse(geo_112, Some("geometry.perface")).unwrap();
    assert_eq!(m112.total_cubes, 1);
    assert_eq!(m112.total_quads, 3);
}

#[test]
fn bedrock_animation_interpolation_attachments_filmstrip_and_raw_frames() {
    let geo = br#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.rifle", "texture_width": 32, "texture_height": 32},
            "bones": [
                {
                    "name": "body",
                    "pivot": [0, 4, 0],
                    "cubes": [{"origin": [-2, 2, -8], "size": [4, 4, 16], "uv": [0, 0]}],
                    "locators": {"muzzle_pos": [0, 4, -8]}
                },
                {
                    "name": "mag",
                    "parent": "body",
                    "pivot": [0, 2, 0],
                    "cubes": [{"origin": [-1, -4, -1], "size": [2, 6, 3], "uv": [0, 0]}]
                }
            ]
        }]
    }"#;
    let att_geo = br#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.suppressor", "texture_width": 16, "texture_height": 16},
            "bones": [{
                "name": "tube",
                "pivot": [0, 0, 0],
                "cubes": [{"origin": [-1, -1, -6], "size": [2, 2, 6], "uv": [0, 0]}]
            }]
        }]
    }"#;
    let anim = br#"{
        "format_version": "1.8.0",
        "animations": {
            "reload": {
                "animation_length": 1.0,
                "loop": false,
                "bones": {
                    "body": {
                        "position": {
                            "0.0": [0, 0, 0],
                            "0.25": {"post": [0, 4, 0], "lerp_mode": "catmullrom"},
                            "0.75": {"post": [0, 4, 0], "lerp_mode": "catmullrom"},
                            "1.0": [0, 0, 0]
                        }
                    },
                    "mag": {
                        "position": {
                            "0.0": [0, 0, 0],
                            "0.5": [0, -8, 0],
                            "1.0": [0, 0, 0]
                        },
                        "rotation": {
                            "0.0": {"post": [0, 0, 0], "lerp_mode": "step"},
                            "0.5": [45, 0, 0]
                        }
                    }
                }
            }
        }
    }"#;

    let anim_set = BedrockAnimationSet::parse(anim).unwrap();
    let clip = anim_set.clips.get("reload").unwrap();

    let body_pos = clip.bones.get("body").unwrap().position.as_ref().unwrap();
    let mid_catmull = body_pos.sample(0.5, [0.0; 3]);
    assert!(
        mid_catmull[1] > 4.2,
        "catmullrom crest between (0,4,4,0) should overshoot above 4.0, got {}",
        mid_catmull[1]
    );

    let mag_pos = clip.bones.get("mag").unwrap().position.as_ref().unwrap();
    let mid_linear = mag_pos.sample(0.25, [0.0; 3]);
    assert!((mid_linear[1] - (-4.0)).abs() < 1e-6);

    let mag_rot = clip.bones.get("mag").unwrap().rotation.as_ref().unwrap();
    assert!((mag_rot.sample(0.49, [0.0; 3])[0] - 0.0).abs() < 1e-6);
    assert!((mag_rot.sample(0.50, [0.0; 3])[0] - 45.0).abs() < 1e-6);

    let model = BedrockModel::parse(geo, None).unwrap();
    let att_model = BedrockModel::parse(att_geo, None).unwrap();
    let mut pose0 = BedrockPose::default();
    let mut pose_mid = BedrockPose::default();
    model.evaluate_pose(Some(clip), 0.0, &mut pose0);
    model.evaluate_pose(Some(clip), 0.5, &mut pose_mid);
    let (m0, v0) = model.mount_transform(&pose0, "muzzle_pos").unwrap();
    let (m1, v1) = model.mount_transform(&pose_mid, "muzzle_pos").unwrap();
    assert!(v0 && v1);
    assert!(
        m1.0[7] > m0.0[7] + 0.25,
        "locator mount must follow animated parent bone"
    );

    let gun_tex = Arc::new(decode_png(&solid_png_bytes(32, 32, 80, 90, 100)).unwrap());
    let att_tex = Arc::new(decode_png(&solid_png_bytes(16, 16, 220, 160, 40)).unwrap());
    let assembly = WeaponAssembly {
        model,
        texture: gun_tex,
        attachments: vec![WeaponAttachment {
            target: "muzzle_pos".to_owned(),
            anchor: att_model.mount_anchor("muzzle_pos"),
            model: att_model,
            texture: att_tex,
            scale: 1.0,
        }],
    };

    let (sw, sh, sheet_rgba, is_rgba) =
        render_weapon_contact_sheet(&assembly, Some(clip), 0.0, 120, 90, 2, BgMode::Transparent);
    assert!(is_rgba);
    assert_eq!(sw, 3 * 120 + 4 * 2);
    assert_eq!(sh, 2 * 90 + 3 * 2);
    let transparent_px = sheet_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] == 0)
        .count();
    let opaque_px = sheet_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] == 255)
        .count();
    assert!(transparent_px > 500 && opaque_px > 500);

    let (fw, fh, film_rgb, film_rgba) = render_weapon_filmstrip(
        &assembly,
        clip,
        4,
        WeaponView::IsoFl,
        100,
        80,
        1,
        BgMode::Dark,
    );
    assert!(!film_rgba);
    assert_eq!(fw, 4 * 100 + 5 * 2);
    assert_eq!(fh, 80 + 2 * 2);
    assert_eq!(film_rgb.len(), fw as usize * fh as usize * 3);

    let tmp = TempDir::new("weapon_raw");
    let raw_path = tmp.path().join("out.raw");
    let metrics = render_weapon_video(
        &assembly,
        Some(clip),
        None,
        WeaponView::IsoFl,
        120,
        80,
        24,
        1,
        BgMode::Dark,
        &raw_path,
    )
    .unwrap();
    assert_eq!(metrics.frames, 24);
    let raw_len = std::fs::metadata(&raw_path).unwrap().len() as usize;
    assert_eq!(raw_len, 24 * 120 * 80 * 3);
}

#[test]
fn cli_preview_subcommands_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_mc-render");
    let tmp = TempDir::new("cli_e2e");
    let pack_dir = create_test_block_pack(&tmp);

    let block_out = tmp.path().join("block.png");
    let status = Command::new(bin)
        .args([
            "preview-block",
            "--block",
            "testmod:red_cube",
            "--assets-dir",
            pack_dir.to_str().unwrap(),
            "--width",
            "96",
            "--height",
            "96",
            "--out",
            block_out.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (bw, bh, _, _) = decode_png_info(&std::fs::read(&block_out).unwrap());
    assert_eq!((bw, bh), (96 * 2 + 6, 96 * 2 + 6));

    let scene_json = tmp.write_file(
        "scene.json",
        br#"{"blocks":[{"x":0,"y":0,"z":0,"id":"testmod:multi_cube","props":{"facing":"south"}}]}"#,
    );
    let scene_out = tmp.path().join("scene.png");
    let status = Command::new(bin)
        .args([
            "preview-scene",
            "--scene",
            scene_json.to_str().unwrap(),
            "--assets-dir",
            pack_dir.to_str().unwrap(),
            "--angle",
            "135,25",
            "--width",
            "128",
            "--height",
            "96",
            "--out",
            scene_out.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (sw, sh, _, _) = decode_png_info(&std::fs::read(&scene_out).unwrap());
    assert_eq!((sw, sh), (128, 96));

    let geo_path = tmp.write_file(
        "gun.geo.json",
        br#"{
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {"identifier": "geometry.cli_gun", "texture_width": 16, "texture_height": 16},
                "bones": [{
                    "name": "root",
                    "pivot": [0, 0, 0],
                    "cubes": [{"origin": [-2, 0, -6], "size": [4, 4, 12], "uv": [0, 0]}]
                }]
            }]
        }"#,
    );
    let tex_path = tmp.write_file("gun.png", &solid_png_bytes(16, 16, 180, 120, 60));
    let anim_path = tmp.write_file(
        "gun.animation.json",
        br#"{
            "format_version": "1.8.0",
            "animations": {
                "fire": {
                    "animation_length": 0.5,
                    "bones": {"root": {"position": {"0.0": [0,0,0], "0.25": [0,0,2], "0.5": [0,0,0]}}}
                }
            }
        }"#,
    );

    let list_out = Command::new(bin)
        .args([
            "preview-weapon",
            "--anim",
            anim_path.to_str().unwrap(),
            "--list-clips",
        ])
        .output()
        .unwrap();
    assert!(list_out.status.success());
    let list_stdout = String::from_utf8_lossy(&list_out.stdout);
    assert!(list_stdout.contains("fire") && list_stdout.contains("0.500s"));

    let weapon_film = tmp.path().join("film.png");
    let status = Command::new(bin)
        .args([
            "preview-weapon",
            "--geo",
            geo_path.to_str().unwrap(),
            "--texture",
            tex_path.to_str().unwrap(),
            "--anim",
            anim_path.to_str().unwrap(),
            "--clip",
            "fire",
            "--filmstrip",
            "4",
            "--width",
            "96",
            "--height",
            "72",
            "--out",
            weapon_film.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (fw, fh, _, _) = decode_png_info(&std::fs::read(&weapon_film).unwrap());
    assert_eq!((fw, fh), (96 * 4 + 10, 72 + 4));

    let weapon_raw = tmp.path().join("fire.raw");
    let bench_out = Command::new(bin)
        .args([
            "preview-weapon",
            "--geo",
            geo_path.to_str().unwrap(),
            "--texture",
            tex_path.to_str().unwrap(),
            "--anim",
            anim_path.to_str().unwrap(),
            "--clip",
            "fire",
            "--fps",
            "30",
            "--width",
            "96",
            "--height",
            "72",
            "--bench",
            "--out",
            weapon_raw.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(bench_out.status.success());
    let raw_len = std::fs::metadata(&weapon_raw).unwrap().len() as usize;
    assert_eq!(raw_len, 15 * 96 * 72 * 3);
    let metrics_val: serde_json::Value =
        serde_json::from_slice(&bench_out.stdout).expect("valid bench json");
    assert_eq!(metrics_val["frames"], 15);
    assert_eq!(metrics_val["fps"], 30);

    let has_ffmpeg = Command::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    let weapon_mp4 = tmp.path().join("fire.mp4");
    let mp4_out = Command::new(bin)
        .args([
            "preview-weapon",
            "--geo",
            geo_path.to_str().unwrap(),
            "--texture",
            tex_path.to_str().unwrap(),
            "--anim",
            anim_path.to_str().unwrap(),
            "--clip",
            "fire",
            "--fps",
            "24",
            "--width",
            "128",
            "--height",
            "96",
            "--out",
            weapon_mp4.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    if has_ffmpeg {
        assert!(mp4_out.status.success());
        assert!(std::fs::metadata(&weapon_mp4).unwrap().len() > 500);
    } else {
        assert!(!mp4_out.status.success());
        let err = String::from_utf8_lossy(&mp4_out.stderr);
        assert!(err.contains("ffmpeg"), "expected ffmpeg error, got {err}");
    }
}

#[test]
fn block_spec_and_variant_listing_handle_multipart_blockstates() {
    let tmp = TempDir::new("multipart");
    let dir = tmp.path().join("mp");
    let bs = r#"{
        "multipart": [
            {"apply": {"model": "testmod:block/post"}},
            {"when": {"north": "true"}, "apply": {"model": "testmod:block/side"}},
            {"when": {"east": "true"}, "apply": {"model": "testmod:block/side", "y": 90}}
        ]
    }"#;
    let p = dir.join("assets/testmod/blockstates/fence.json");
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, bs).unwrap();

    let pack = AssetPack::open_dir(&dir).unwrap();
    let variants = pack.blockstate_variants("testmod:fence", 16);
    assert_eq!(variants.len(), 4);
    let expected: BTreeMap<String, String> = BTreeMap::from([
        ("east".to_owned(), "true".to_owned()),
        ("north".to_owned(), "true".to_owned()),
    ]);
    assert!(variants.contains(&expected));
}

#[test]
fn cli_attach_on_bone_and_turntable_raw_frames() {
    let bin = env!("CARGO_BIN_EXE_mc-render");
    let tmp = TempDir::new("cli_attach_turntable");
    let pack_dir = create_test_block_pack(&tmp);

    let block_raw = tmp.path().join("turn.raw");
    let status = Command::new(bin)
        .args([
            "preview-block",
            "--block",
            "testmod:red_cube",
            "--assets-dir",
            pack_dir.to_str().unwrap(),
            "--turntable",
            "4",
            "--fps",
            "24",
            "--width",
            "64",
            "--height",
            "64",
            "--out",
            block_raw.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(
        std::fs::metadata(&block_raw).unwrap().len() as usize,
        4 * 64 * 64 * 3
    );

    let host_geo = tmp.write_file(
        "host.geo.json",
        br#"{
            "format_version": "1.10.0",
            "geometry.host": {
                "texturewidth": 16,
                "textureheight": 16,
                "bones": [{
                    "name": "rail_bone",
                    "pivot": [0, 4, 0],
                    "cubes": [{"origin": [-2, 0, -6], "size": [4, 4, 12], "uv": [0, 0]}]
                }]
            }
        }"#,
    );
    let scope_geo = tmp.write_file(
        "scope.geo.json",
        br#"{
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {"identifier": "geometry.scope", "texture_width": 16, "texture_height": 16},
                "bones": [{
                    "name": "optic",
                    "pivot": [0, 0, 0],
                    "cubes": [{"origin": [-1, 0, -2], "size": [2, 3, 4], "uv": [0, 0]}]
                }]
            }]
        }"#,
    );
    let host_tex = tmp.write_file("host.png", &solid_png_bytes(16, 16, 50, 50, 55));
    let scope_tex = tmp.write_file("scope.png", &solid_png_bytes(16, 16, 20, 230, 40));
    let attach_arg = format!(
        "rail_bone={}:{}:scale=1.2",
        scope_geo.display(),
        scope_tex.display()
    );
    let shot_out = tmp.path().join("attached.png");
    let status = Command::new(bin)
        .args([
            "preview-weapon",
            "--geo",
            host_geo.to_str().unwrap(),
            "--texture",
            host_tex.to_str().unwrap(),
            "--attach",
            &attach_arg,
            "--view",
            "left",
            "--width",
            "160",
            "--height",
            "120",
            "--out",
            shot_out.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (w, h, _, rgb) = decode_png_info(&std::fs::read(&shot_out).unwrap());
    assert_eq!((w, h), (160, 120));
    let green_scope_px = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|px| px[1] > 120 && px[0] < 70 && px[2] < 70)
        .count();
    assert!(
        green_scope_px > 50,
        "expected visible green scope mounted on bone, got {green_scope_px}"
    );
}

#[test]
fn additive_blending_composes_base_and_overlay_tracks() {
    let geo = br#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.blend_test", "texture_width": 16, "texture_height": 16},
            "bones": [
                {"name": "root", "pivot": [0, 0, 0]},
                {"name": "righthand", "parent": "root", "pivot": [0, 0, 0]},
                {"name": "gun", "parent": "root", "pivot": [0, 0, 0], "cubes": [{"origin": [-1, -1, -4], "size": [2, 2, 8], "uv": [0, 0]}]}
            ]
        }]
    }"#;
    let anim = br#"{
        "format_version": "1.8.0",
        "animations": {
            "static_idle": {
                "animation_length": 0.04,
                "loop": true,
                "bones": {
                    "righthand": {"position": [4, 2, 0], "rotation": [10, 0, 0]},
                    "gun": {"position": [0, 4, 0], "scale": [2, 2, 2]}
                }
            },
            "idle": {
                "animation_length": 1.0,
                "loop": true,
                "bones": {
                    "gun": {"position": {"0.0": [0, 4, 0], "1.0": [0, 4, 0]}, "scale": [0.5, 0.5, 0.5]}
                }
            }
        }
    }"#;

    let model = BedrockModel::parse(geo, None).unwrap();
    let set = BedrockAnimationSet::parse(anim).unwrap();
    let base = set.clips.get("static_idle").unwrap();
    let overlay = set.clips.get("idle").unwrap();

    assert!(is_default_additive_clip("idle"));
    assert!(is_default_additive_clip("shoot"));
    assert!(is_default_additive_clip("run_start"));
    assert!(is_default_additive_clip("walk_forward"));
    assert!(!is_default_additive_clip("reload_empty"));

    let mut pose_add = BedrockPose::default();
    model.evaluate_pose_blended(Some(base), 0.5, Some(overlay), 0.5, true, &mut pose_add);
    let gun_idx = model.bone_index["gun"];
    let rh_idx = model.bone_index["righthand"];
    let (_, gy, _) = pose_add.world_mats[gun_idx].apply_point(0.0, 0.0, 0.0);
    assert!((gy - 0.5).abs() < 1e-6, "additive gun y={gy}");
    assert!((pose_add.world_mats[gun_idx].0[0] - 1.0).abs() < 1e-6);
    let (rx, ry, _) = pose_add.world_mats[rh_idx].apply_point(0.0, 0.0, 0.0);
    assert!((rx - (-0.25)).abs() < 1e-6 && (ry - 0.125).abs() < 1e-6);

    let mut pose_ovr = BedrockPose::default();
    model.evaluate_pose_blended(Some(base), 0.5, Some(overlay), 0.5, false, &mut pose_ovr);
    let (_, gy_ovr, _) = pose_ovr.world_mats[gun_idx].apply_point(0.0, 0.0, 0.0);
    assert!((gy_ovr - 0.25).abs() < 1e-6, "override gun y={gy_ovr}");
    assert!((pose_ovr.world_mats[gun_idx].0[0] - 0.5).abs() < 1e-6);
}

#[test]
fn first_person_camera_hands_and_camera_shake() {
    let geo = br#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.fp_test", "texture_width": 16, "texture_height": 16},
            "bones": [
                {"name": "root", "pivot": [0, 0, 0]},
                {"name": "gun", "parent": "root", "pivot": [0, 0, 0], "cubes": [{"origin": [-1.5, -1.5, -8], "size": [3, 3, 12], "uv": [0, 0]}]},
                {"name": "righthand_pos", "parent": "root", "pivot": [6, -6, -4]},
                {"name": "lefthand_pos", "parent": "root", "pivot": [-6, -6, -4]},
                {"name": "idle_view", "pivot": [3, 2, 12]},
                {"name": "iron_view", "pivot": [0, 2.5, 6]},
                {"name": "camera", "pivot": [3, 2, 12]}
            ]
        }]
    }"#;
    let anim = br#"{
        "format_version": "1.8.0",
        "animations": {
            "kick": {
                "animation_length": 0.5,
                "bones": {
                    "camera": {"rotation": {"0.0": [0, 0, 0], "0.25": [-12, 0, 0], "0.5": [0, 0, 0]}}
                }
            }
        }
    }"#;

    let model = BedrockModel::parse(geo, None).unwrap();
    let anim_set = BedrockAnimationSet::parse(anim).unwrap();
    let clip = anim_set.clips.get("kick").unwrap();
    let mut pose0 = BedrockPose::default();
    let mut pose_kick = BedrockPose::default();
    model.evaluate_pose(Some(clip), 0.0, &mut pose0);
    model.evaluate_pose(Some(clip), 0.25, &mut pose_kick);

    let basis0 = model.first_person_camera(&pose0, false).unwrap();
    assert!((basis0.eye[0] - (-3.0 / 16.0)).abs() < 1e-6);
    assert!(basis0.forward[2] < -0.99);
    let basis_kick = model.first_person_camera(&pose_kick, false).unwrap();
    assert!(
        basis_kick.forward[1] > 0.15,
        "expected upward recoil camera pitch, got fwd={:?}",
        basis_kick.forward
    );
    let ads_basis = model.first_person_camera(&pose0, true).unwrap();
    assert!(ads_basis.eye[0].abs() < 1e-6);

    let assembly = WeaponAssembly {
        model,
        texture: Arc::new(decode_png(&solid_png_bytes(16, 16, 70, 80, 90)).unwrap()),
        attachments: Vec::new(),
    };
    let bounds = assembly.bounds_at(None, 0.0);
    let player_assets = PlayerRenderAssets::from_skin(None);
    let mut scratch = ViewScratch::new(160, 90, 1, BgMode::Dark, WeaponView::FirstPerson);

    let cfg_no_hands = WeaponRenderConfig {
        hands: false,
        ..WeaponRenderConfig::default()
    };
    let mut rgb_no_hands = Vec::new();
    MeshRenderer::render_view_rgb(
        &assembly,
        &cfg_no_hands,
        &player_assets,
        WeaponView::FirstPerson,
        0.0,
        bounds,
        bounds,
        None,
        160,
        90,
        &mut scratch,
        &mut rgb_no_hands,
    );

    let cfg_hands = WeaponRenderConfig {
        hands: true,
        ..WeaponRenderConfig::default()
    };
    let mut rgb_hands = Vec::new();
    MeshRenderer::render_view_rgb(
        &assembly,
        &cfg_hands,
        &player_assets,
        WeaponView::FirstPerson,
        0.0,
        bounds,
        bounds,
        None,
        160,
        90,
        &mut scratch,
        &mut rgb_hands,
    );

    let diff_px = rgb_no_hands
        .as_chunks::<3>()
        .0
        .iter()
        .zip(rgb_hands.as_chunks::<3>().0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        diff_px > 200,
        "expected FP hands to draw visible pixels, diff={diff_px}"
    );
}

#[test]
fn player_animator_rig_easing_and_hand_mount() {
    let pa_json = br#"{
        "format_version": "1.8.0",
        "animations": {
            "hold_upper": {
                "animation_length": 2.0,
                "loop": true,
                "bones": {
                    "torso": {"rotation": {"0.0": {"post": [3, -20, 0], "lerp_mode": "INOUTSINE"}, "2.0": {"post": [3, -20, 0], "lerp_mode": "INOUTSINE"}}},
                    "right_arm": {
                        "rotation": {"0.0": {"post": [-108, -10, 6], "lerp_mode": "INOUTSINE"}, "1.0": {"post": [-90, 0, 0], "lerp_mode": "OUTQUAD"}},
                        "position": {"0.0": {"post": [0, 1.2, -0.6], "lerp_mode": "INOUTSINE"}}
                    },
                    "leftArm": {"rotation": {"0.0": {"post": [-96, 36, -8], "lerp_mode": "step"}, "1.0": {"post": [-60, 10, 0], "lerp_mode": "catmullrom"}}}
                }
            },
            "hold_lower": {
                "animation_length": 2.0,
                "loop": true,
                "bones": {
                    "rightLeg": {"rotation": {"0.0": {"post": [10, -12, 5], "lerp_mode": "INOUTSINE"}}},
                    "left_leg": {"rotation": {"0.0": {"post": [-8, 8, -4], "lerp_mode": "INOUTSINE"}}}
                }
            }
        }
    }"#;

    let set = PlayerAnimationSet::parse(pa_json).unwrap();
    let hold = set.resolve_clip(Some("hold_upper")).unwrap().unwrap();
    let lower = set.lower_fallback_for(Some(hold));
    assert!(lower.is_some());

    let pose = evaluate_player_pose(Some(hold), lower, 0.0);
    let (wx, wy, wz) = pose.right_hand_item_mount.apply_point(0.0, 0.0, 0.0);
    assert!(wx > 0.0 && wy > 1.5 && wz < -0.4, "wrist=({wx},{wy},{wz})");

    let (mx, my, mz) = pose.right_hand_item_mount.apply_point(0.0, 0.0, -1.0);
    assert!(
        mz < wz && my > wy,
        "RPG-7 forward points forward and up: ({mx},{my},{mz})"
    );

    let rig = PlayerRig::new(false);
    let skin = default_steve_skin();
    assert_eq!((skin.w, skin.h), (64, 64));
    let bounds = rig.bounds(&pose);
    assert!(bounds.max_y > 1.8 && bounds.min_y < 0.2);
}

#[test]
fn cli_fp_3p_side_by_side_png_and_video() {
    let bin = env!("CARGO_BIN_EXE_mc-render");
    let tmp = TempDir::new("cli_fp3p");

    let geo_path = tmp.write_file(
        "launcher.geo.json",
        br#"{
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {"identifier": "geometry.launcher", "texture_width": 16, "texture_height": 16},
                "bones": [
                    {"name": "root", "pivot": [0, 0, 0]},
                    {"name": "gun", "parent": "root", "pivot": [0, 0, 0], "cubes": [{"origin": [-1.5, -1.5, -14], "size": [3, 3, 24], "uv": [0, 0]}]},
                    {"name": "righthand_pos", "parent": "root", "pivot": [6, -5, -2]},
                    {"name": "lefthand_pos", "parent": "root", "pivot": [-6, -5, -6]},
                    {"name": "idle_view", "pivot": [3, 2, 10]},
                    {"name": "iron_view", "pivot": [0, 2.2, 6]},
                    {"name": "camera", "pivot": [3, 2, 10]},
                    {"name": "positioning", "pivot": [0, 0, 0]},
                    {"name": "thirdperson_hand", "parent": "positioning", "pivot": [0, -2, -2]}
                ]
            }]
        }"#,
    );
    let tex_path = tmp.write_file("launcher.png", &solid_png_bytes(16, 16, 130, 95, 55));
    let skin_path = tmp.write_file("skin.png", &solid_png_bytes(64, 64, 210, 150, 110));
    let anim_path = tmp.write_file(
        "launcher.animation.json",
        br#"{
            "format_version": "1.8.0",
            "animations": {
                "static_idle": {
                    "animation_length": 0.04,
                    "loop": true,
                    "bones": {
                        "righthand_pos": {"rotation": [90, 0, 0]},
                        "lefthand_pos": {"rotation": [90, 0, 0]}
                    }
                },
                "idle": {
                    "animation_length": 0.5,
                    "loop": true,
                    "bones": {
                        "root": {"position": {"0.0": [0, 0, 0], "0.25": [0, 0.5, 0], "0.5": [0, 0, 0]}}
                    }
                }
            }
        }"#,
    );
    let player_anim_path = tmp.write_file(
        "launcher.player_animation.json",
        br#"{
            "format_version": "1.8.0",
            "animations": {
                "hold_upper": {
                    "animation_length": 0.5,
                    "loop": true,
                    "bones": {
                        "torso": {"rotation": {"0.0": {"post": [2, -16, 0], "lerp_mode": "INOUTSINE"}}},
                        "rightArm": {"rotation": {"0.0": {"post": [-95, -10, 0], "lerp_mode": "INOUTSINE"}, "0.5": {"post": [-98, -10, 0], "lerp_mode": "INOUTSINE"}}},
                        "leftArm": {"rotation": {"0.0": {"post": [-85, 30, 0], "lerp_mode": "INOUTSINE"}}}
                    }
                }
            }
        }"#,
    );

    let fp3p_png = tmp.path().join("fp3p.png");
    let status = Command::new(bin)
        .args([
            "preview-weapon",
            "--geo",
            geo_path.to_str().unwrap(),
            "--texture",
            tex_path.to_str().unwrap(),
            "--anim",
            anim_path.to_str().unwrap(),
            "--base-anim",
            "static_idle",
            "--clip",
            "idle",
            "--additive",
            "--hands",
            "--skin",
            skin_path.to_str().unwrap(),
            "--fov",
            "70",
            "--player-anim",
            player_anim_path.to_str().unwrap(),
            "--player-clip",
            "hold_upper",
            "--tp-scale",
            "0.78",
            "--view",
            "fp+3p",
            "--width",
            "320",
            "--height",
            "90",
            "--out",
            fp3p_png.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (w, h, _, rgb) = decode_png_info(&std::fs::read(&fp3p_png).unwrap());
    assert_eq!((w, h), (320, 90));

    let left_non_bg = (0..h as usize)
        .flat_map(|y| (0..158usize).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let i = (y * w as usize + x) * 3;
            rgb[i] > 60 || rgb[i + 1] > 60
        })
        .count();
    let right_non_bg = (0..h as usize)
        .flat_map(|y| (162..w as usize).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let i = (y * w as usize + x) * 3;
            rgb[i] > 60 || rgb[i + 1] > 60
        })
        .count();
    assert!(left_non_bg > 50, "expected FP geometry on left half");
    assert!(right_non_bg > 50, "expected 3P Steve+gun on right half");

    let has_ffmpeg = Command::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if has_ffmpeg {
        let fp3p_mp4 = tmp.path().join("fp3p.mp4");
        let out = Command::new(bin)
            .args([
                "preview-weapon",
                "--geo",
                geo_path.to_str().unwrap(),
                "--texture",
                tex_path.to_str().unwrap(),
                "--anim",
                anim_path.to_str().unwrap(),
                "--base-anim",
                "static_idle",
                "--clip",
                "idle",
                "--player-anim",
                player_anim_path.to_str().unwrap(),
                "--player-clip",
                "hold_upper",
                "--view",
                "fp+3p",
                "--fps",
                "60",
                "--width",
                "320",
                "--height",
                "90",
                "--bench",
                "--out",
                fp3p_mp4.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(out.status.success());
        assert!(std::fs::metadata(&fp3p_mp4).unwrap().len() > 500);
        let metrics_val: serde_json::Value =
            serde_json::from_slice(&out.stdout).expect("valid bench json");
        assert_eq!(metrics_val["frames"], 30);
        assert_eq!(metrics_val["fps"], 60);
    }
}

fn solid_rgba_png_bytes(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(w as usize * h as usize * 4);
    for _ in 0..(w * h) {
        buf.extend_from_slice(&rgba);
    }
    encode_rgba_png(w, h, &buf).unwrap()
}

fn uniform_wearable_geo() -> &'static str {
    r#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.test_uniform",
                "texture_width": 128,
                "texture_height": 96
            },
            "bones": [
                {
                    "name": "head",
                    "pivot": [0, 24, 0],
                    "cubes": [
                        {"origin": [-4, 24, -4], "size": [8, 8, 8], "uv": [0, 0]}
                    ]
                },
                {
                    "name": "body",
                    "pivot": [0, 24, 0],
                    "cubes": [
                        {"origin": [-4, 12, -2], "size": [8, 12, 4], "uv": [16, 16]}
                    ]
                },
                {
                    "name": "bandolier",
                    "parent": "body",
                    "pivot": [0, 20, -2],
                    "cubes": [
                        {"origin": [-3, 14, -3], "size": [6, 4, 1], "uv": [0, 32]}
                    ]
                },
                {
                    "name": "armorRightArm",
                    "pivot": [-5, 22, 0],
                    "cubes": [
                        {"origin": [-8, 12, -2], "size": [4, 12, 4], "uv": [40, 16]}
                    ]
                },
                {
                    "name": "shoulder",
                    "parent": "armorRightArm",
                    "pivot": [-6, 22, 0],
                    "cubes": [
                        {"origin": [-9, 20, -3], "size": [5, 5, 6], "uv": [64, 0]}
                    ]
                },
                {
                    "name": "bipedLeftArm",
                    "pivot": [5, 22, 0],
                    "cubes": [
                        {"origin": [4, 12, -2], "size": [4, 12, 4], "uv": [40, 16]}
                    ]
                },
                {
                    "name": "right_boot",
                    "pivot": [-1.9, 12, 0],
                    "cubes": [
                        {"origin": [-3.9, 0, -2], "size": [4, 12, 4], "uv": [0, 16]}
                    ]
                },
                {
                    "name": "left_leg",
                    "pivot": [1.9, 12, 0],
                    "cubes": [
                        {"origin": [-0.1, 0, -2], "size": [4, 12, 4], "uv": [0, 16]}
                    ]
                }
            ]
        }]
    }"#
}

#[test]
fn bedrock_supersampled_12x_normalized_uv_scaling() {
    let geo = r#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.hi_res_uv",
                "texture_width": 128,
                "texture_height": 96
            },
            "bones": [{
                "name": "root",
                "pivot": [0, 0, 0],
                "cubes": [
                    {
                        "origin": [-8, 0, -4],
                        "size": [8, 8, 8],
                        "uv": [64, 48]
                    },
                    {
                        "origin": [0, 0, -4],
                        "size": [8, 8, 8],
                        "uv": {
                            "north": {"uv": [0, 0], "uv_size": [32, 32]},
                            "south": {"uv": [96, 0]}
                        }
                    }
                ]
            }]
        }]
    }"#;
    let model = BedrockModel::parse(geo.as_bytes(), None).unwrap();
    assert_eq!(model.texture_width, 128.0);
    assert_eq!(model.texture_height, 96.0);

    let box_north = &model.bones[0].quads[0];
    assert!((box_north.uvs[0][0] - (64.0 + 8.0) / 128.0).abs() < 1e-5);
    assert!((box_north.uvs[0][1] - (48.0 + 8.0) / 96.0).abs() < 1e-5);
    assert!((box_north.uvs[2][0] - (64.0 + 16.0) / 128.0).abs() < 1e-5);
    assert!((box_north.uvs[2][1] - (48.0 + 16.0) / 96.0).abs() < 1e-5);

    let per_face_south = &model.bones[0].quads[7];
    assert!((per_face_south.uvs[0][0] - 96.0 / 128.0).abs() < 1e-5);
    assert!((per_face_south.uvs[2][0] - 104.0 / 128.0).abs() < 1e-5);

    let hi_w = 1536usize;
    let hi_h = 1152usize;
    let mut pix = vec![
        Texel {
            r: 20,
            g: 20,
            b: 20,
            a: 255
        };
        hi_w * hi_h
    ];
    for y in (hi_h / 2)..hi_h {
        for x in (hi_w / 2)..hi_w {
            pix[y * hi_w + x] = Texel {
                r: 235,
                g: 40,
                b: 40,
                a: 255,
            };
        }
    }
    for y in 0..(hi_h / 3) {
        for x in 0..(hi_w / 4) {
            pix[y * hi_w + x] = Texel {
                r: 30,
                g: 220,
                b: 60,
                a: 255,
            };
        }
    }
    let tex = Arc::new(TexImage {
        w: hi_w,
        h: hi_h,
        pix,
        has_transparent: false,
        has_translucent: false,
        mips: Mips::default(),
    });
    let asm = WeaponAssembly {
        model,
        texture: tex,
        attachments: Vec::new(),
    };
    let bounds = asm.bounds_at(None, 0.0);
    let mut scratch = FrameScratch::new(128, 96, 1, BgMode::Dark);
    let mut rgb = Vec::new();
    MeshRenderer::render_frame_rgb(
        &asm,
        None,
        0.0,
        bounds,
        0.0,
        0.0,
        36.0,
        128,
        96,
        &mut scratch,
        &mut rgb,
    );
    let has_red = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .any(|p| p[0] > 140 && p[1] < 60 && p[2] < 60);
    let has_green = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .any(|p| p[1] > 140 && p[0] < 60 && p[2] < 80);
    assert!(
        has_red && has_green,
        "expected both 12x supersampled quadrants sampled via normalized UV"
    );
}

#[test]
fn slim_arms_skin_outer_layers_and_vanilla_two_layer_armor_with_tint() {
    let classic = PlayerRig::with_options(false, false);
    let slim = PlayerRig::with_options(true, false);
    let slim_with_overlay = PlayerRig::with_options(true, true);
    assert_eq!(classic.right_arm.len(), 6);
    assert_eq!(slim.right_arm.len(), 6);
    assert_eq!(slim_with_overlay.right_arm.len(), 12);
    assert_eq!(slim_with_overlay.fp_right_arm.len(), 12);

    let width_of = |quads: &[mc_render::bedrock::BedrockQuad]| -> f32 {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        for q in quads {
            for v in &q.verts {
                min_x = min_x.min(v[0]);
                max_x = max_x.max(v[0]);
            }
        }
        max_x - min_x
    };
    assert!((width_of(&classic.right_arm) - 4.0 / 16.0).abs() < 1e-5);
    assert!((width_of(&slim.right_arm) - 3.0 / 16.0).abs() < 1e-5);
    assert!((width_of(&classic.fp_right_arm) - 4.0 / 16.0).abs() < 1e-5);
    assert!((width_of(&slim.fp_right_arm) - 3.0 / 16.0).abs() < 1e-5);

    let armor_rig = ArmorRig::new();
    assert_eq!(armor_rig.layer1_head.len(), 12);
    assert_eq!(armor_rig.layer1_left_arm.len(), 6);
    assert_eq!(armor_rig.layer2_torso.len(), 6);
    assert!(
        (armor_rig.layer1_left_arm[0].uvs[0][0] - armor_rig.layer1_right_arm[0].uvs[2][0]).abs()
            < 1e-5
    );

    let tint = parse_hex_tint("#ff4020").unwrap();
    let white = TexImage {
        w: 64,
        h: 32,
        pix: vec![
            Texel {
                r: 255,
                g: 255,
                b: 255,
                a: 255
            };
            64 * 32
        ],
        has_transparent: false,
        has_translucent: false,
        mips: Mips::default(),
    };
    let tinted = tint_texture(&white, tint);
    assert_eq!(tinted.pix[0].r, 255);
    assert_eq!(tinted.pix[0].g, 64);
    assert_eq!(tinted.pix[0].b, 32);

    let wearable_model = BedrockModel::parse(uniform_wearable_geo().as_bytes(), None).unwrap();
    let wearable = Arc::new(Wearable::new(wearable_model, default_steve_skin()));

    let auto_hide = PlayerRenderAssets::from_appearance(&CharacterAppearance {
        skin: Some(default_steve_skin()),
        wearables: vec![Arc::clone(&wearable)],
        ..CharacterAppearance::default()
    });
    assert!(!auto_hide.rig.include_overlays);
    assert!(auto_hide.suppress_fp_right_armor);
    assert!(auto_hide.suppress_fp_left_armor);

    let keep_outer = PlayerRenderAssets::from_appearance(&CharacterAppearance {
        skin: Some(default_steve_skin()),
        keep_skin_outer: true,
        wearables: vec![wearable],
        ..CharacterAppearance::default()
    });
    assert!(keep_outer.rig.include_overlays);

    let explicit_hide = PlayerRenderAssets::from_appearance(&CharacterAppearance {
        skin: Some(default_steve_skin()),
        hide_skin_outer: true,
        ..CharacterAppearance::default()
    });
    assert!(!explicit_hide.rig.include_overlays);
}

#[test]
fn wearable_humanoid_alignment_nested_children_3p_and_1p_arm_attachment() {
    let model = BedrockModel::parse(uniform_wearable_geo().as_bytes(), None).unwrap();
    let wearable = Wearable::new(model, default_steve_skin());
    assert_eq!(
        wearable.bone_slots[wearable.model.bone_index["head"]],
        Some(HumanoidSlot::Head)
    );
    assert_eq!(
        wearable.bone_slots[wearable.model.bone_index["bandolier"]],
        Some(HumanoidSlot::Body)
    );
    assert_eq!(
        wearable.bone_slots[wearable.model.bone_index["armorRightArm"]],
        Some(HumanoidSlot::RightArm)
    );
    assert_eq!(
        wearable.bone_slots[wearable.model.bone_index["shoulder"]],
        Some(HumanoidSlot::RightArm)
    );
    assert_eq!(
        wearable.bone_slots[wearable.model.bone_index["bipedLeftArm"]],
        Some(HumanoidSlot::LeftArm)
    );
    assert_eq!(
        wearable.bone_slots[wearable.model.bone_index["right_boot"]],
        Some(HumanoidSlot::RightLeg)
    );
    assert_eq!(
        wearable.bone_slots[wearable.model.bone_index["left_leg"]],
        Some(HumanoidSlot::LeftLeg)
    );

    let rig = PlayerRig::new(false);
    let rest_pose = PlayerPose::default();
    let r_idx = wearable.model.bone_index["armorRightArm"];
    let worn = rest_pose.slot_deltas()[HumanoidSlot::RightArm as usize]
        .mul(&wearable.bind_pose.world_mats[r_idx]);
    let mut w_min = [f64::INFINITY; 3];
    let mut w_max = [f64::NEG_INFINITY; 3];
    for q in &wearable.model.bones[r_idx].quads {
        for v in &q.verts {
            let (x, y, z) = worn.apply_point(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            w_min[0] = w_min[0].min(x);
            w_min[1] = w_min[1].min(y);
            w_min[2] = w_min[2].min(z);
            w_max[0] = w_max[0].max(x);
            w_max[1] = w_max[1].max(y);
            w_max[2] = w_max[2].max(z);
        }
    }
    let mut s_min = [f64::INFINITY; 3];
    let mut s_max = [f64::NEG_INFINITY; 3];
    for q in &rig.right_arm {
        for v in &q.verts {
            let (x, y, z) =
                rest_pose
                    .right_arm
                    .apply_point(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            s_min[0] = s_min[0].min(x);
            s_min[1] = s_min[1].min(y);
            s_min[2] = s_min[2].min(z);
            s_max[0] = s_max[0].max(x);
            s_max[1] = s_max[1].max(y);
            s_max[2] = s_max[2].max(z);
        }
    }
    for c in 0..3 {
        assert!((w_min[c] - s_min[c]).abs() < 1e-5, "3P min[{c}] mismatch");
        assert!((w_max[c] - s_max[c]).abs() < 1e-5, "3P max[{c}] mismatch");
    }

    let fp_xform = fp_from_humanoid_world();
    let mut fp_w_min = [f64::INFINITY; 3];
    let mut fp_w_max = [f64::NEG_INFINITY; 3];
    for q in &wearable.model.bones[r_idx].quads {
        for v in &q.verts {
            let m = fp_xform.mul(&wearable.bind_pose.world_mats[r_idx]);
            let (x, y, z) = m.apply_point(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            fp_w_min[0] = fp_w_min[0].min(x);
            fp_w_min[1] = fp_w_min[1].min(y);
            fp_w_min[2] = fp_w_min[2].min(z);
            fp_w_max[0] = fp_w_max[0].max(x);
            fp_w_max[1] = fp_w_max[1].max(y);
            fp_w_max[2] = fp_w_max[2].max(z);
        }
    }
    let mut fp_s_min = [f64::INFINITY; 3];
    let mut fp_s_max = [f64::NEG_INFINITY; 3];
    for q in &rig.fp_right_arm {
        for v in &q.verts {
            fp_s_min[0] = fp_s_min[0].min(f64::from(v[0]));
            fp_s_min[1] = fp_s_min[1].min(f64::from(v[1]));
            fp_s_min[2] = fp_s_min[2].min(f64::from(v[2]));
            fp_s_max[0] = fp_s_max[0].max(f64::from(v[0]));
            fp_s_max[1] = fp_s_max[1].max(f64::from(v[1]));
            fp_s_max[2] = fp_s_max[2].max(f64::from(v[2]));
        }
    }
    for c in 0..3 {
        assert!(
            (fp_w_min[c] - fp_s_min[c]).abs() < 1e-5,
            "1P min[{c}] mismatch"
        );
        assert!(
            (fp_w_max[c] - fp_s_max[c]).abs() < 1e-5,
            "1P max[{c}] mismatch"
        );
    }

    let sit_pose = evaluate_passenger_pose(PassengerStance::Sit, None, None, 0.0);
    let deltas = sit_pose.slot_deltas();
    let shoulder_idx = wearable.model.bone_index["shoulder"];
    let shoulder_world =
        deltas[HumanoidSlot::RightArm as usize].mul(&wearable.bind_pose.world_mats[shoulder_idx]);
    let (_, _, sz_rest) = wearable.bind_pose.world_mats[shoulder_idx].apply_point(0.375, 0.75, 0.0);
    let (_, _, sz_sit) = shoulder_world.apply_point(0.375, 0.75, 0.0);
    assert!(
        (sz_sit - sz_rest).abs() > 0.2,
        "child bone must follow parent arm animation"
    );
}

#[test]
fn cli_preview_character_sheet_single_transparent_and_turntable() {
    let tmp = TempDir::new("cli_character");
    let bin = env!("CARGO_BIN_EXE_mc-render");
    let skin_path = tmp.write_file("skin.png", &solid_png_bytes(64, 64, 180, 140, 110));
    let armor1_path = tmp.write_file(
        "armor1.png",
        &solid_rgba_png_bytes(64, 32, [220, 220, 220, 255]),
    );
    let armor2_path = tmp.write_file(
        "armor2.png",
        &solid_rgba_png_bytes(64, 32, [160, 160, 180, 255]),
    );
    let wear_geo = tmp.write_file("uniform.geo.json", uniform_wearable_geo().as_bytes());
    let wear_tex = tmp.write_file("uniform.png", &solid_png_bytes(256, 192, 60, 150, 70));
    let wear_spec = format!("{}={}", wear_geo.display(), wear_tex.display());

    let armor_sheet = tmp.path().join("char_armor_sheet.png");
    let status = Command::new(bin)
        .args([
            "preview-character",
            "--skin",
            skin_path.to_str().unwrap(),
            "--slim",
            "--armor-layer1",
            armor1_path.to_str().unwrap(),
            "--armor-layer2",
            armor2_path.to_str().unwrap(),
            "--armor-tint",
            "#ff4040",
            "--width",
            "96",
            "--height",
            "128",
            "--ssaa",
            "1",
            "--out",
            armor_sheet.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (aw, ah, act, argb) = decode_png_info(&std::fs::read(&armor_sheet).unwrap());
    assert_eq!((aw, ah), (3 * 96 + 4 * 2, 2 * 128 + 3 * 2));
    assert_eq!(act, png::ColorType::Rgb);
    let red_armor_px = argb
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| p[0] > p[1].saturating_add(60) && p[0] > p[2].saturating_add(60))
        .count();
    assert!(red_armor_px > 500, "expected red-tinted armor pixels");

    let sheet_png = tmp.path().join("char_sheet.png");
    let status = Command::new(bin)
        .args([
            "preview-character",
            "--skin",
            skin_path.to_str().unwrap(),
            "--slim",
            "--wearable",
            &wear_spec,
            "--width",
            "96",
            "--height",
            "128",
            "--ssaa",
            "1",
            "--out",
            sheet_png.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (w, h, ct, rgb) = decode_png_info(&std::fs::read(&sheet_png).unwrap());
    assert_eq!((w, h), (3 * 96 + 4 * 2, 2 * 128 + 3 * 2));
    assert_eq!(ct, png::ColorType::Rgb);
    let green_px = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| p[1] > p[0].saturating_add(25) && p[1] > p[2].saturating_add(25))
        .count();
    assert!(green_px > 400, "expected green wearable uniform pixels");

    let front_png = tmp.path().join("char_front.png");
    let status = Command::new(bin)
        .args([
            "preview-character",
            "--wearable",
            &wear_spec,
            "--view",
            "front",
            "--transparent",
            "--width",
            "96",
            "--height",
            "128",
            "--ssaa",
            "1",
            "--out",
            front_png.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (fw, fh, fct, rgba) = decode_png_info(&std::fs::read(&front_png).unwrap());
    assert_eq!((fw, fh), (96, 128));
    assert_eq!(fct, png::ColorType::Rgba);
    assert_eq!(rgba[3], 0, "expected transparent background corner");
    assert!(rgba.as_chunks::<4>().0.iter().any(|p| p[3] == 255));

    let turn_raw = tmp.path().join("char_turn.raw");
    let status = Command::new(bin)
        .args([
            "preview-character",
            "--wearable",
            &wear_spec,
            "--turntable",
            "--duration",
            "0.25",
            "--fps",
            "24",
            "--width",
            "64",
            "--height",
            "64",
            "--out",
            turn_raw.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(std::fs::metadata(&turn_raw).unwrap().len(), 6 * 64 * 64 * 3);

    let cfg = CharacterRenderConfig {
        appearance: CharacterAppearance::default(),
        floor: true,
        ..CharacterRenderConfig::default()
    };
    let (sw, sh, _, is_rgba) = render_character_sheet(&cfg, 0.0, 64, 80, 1, BgMode::Dark);
    assert!(!is_rgba);
    assert_eq!((sw, sh), (3 * 64 + 8, 2 * 80 + 6));
    assert_eq!(
        CharacterView::parse("turntable").unwrap(),
        CharacterView::Turntable
    );
}

#[test]
fn cli_preview_item_3d_and_2d_generated_all_views_and_turntable() {
    let tmp = TempDir::new("cli_item");
    let pack = tmp.path().join("pack");
    let bin = env!("CARGO_BIN_EXE_mc-render");

    let item_3d_tex = solid_png_bytes(16, 16, 220, 45, 45);
    let mut badge_rgba = vec![0u8; 16 * 16 * 4];
    for y in 3..13 {
        for x in 3..13 {
            let idx = (y * 16 + x) * 4;
            badge_rgba[idx] = 40;
            badge_rgba[idx + 1] = 180;
            badge_rgba[idx + 2] = 240;
            badge_rgba[idx + 3] = 255;
        }
    }
    let badge_png = encode_rgba_png(16, 16, &badge_rgba).unwrap();

    let model_3d = r##"{
        "textures": {"body": "testmod:item/medkit"},
        "elements": [{
            "from": [2, 2, 5],
            "to": [14, 12, 11],
            "faces": {
                "north": {"texture": "#body", "tintindex": 0},
                "south": {"texture": "#body", "tintindex": 0},
                "east": {"texture": "#body"},
                "west": {"texture": "#body"},
                "up": {"texture": "#body"},
                "down": {"texture": "#body"}
            }
        }],
        "display": {
            "gui": {"rotation": [30, 225, 0], "scale": [0.75, 0.75, 0.75]},
            "firstperson_righthand": {"rotation": [0, 45, 0], "scale": [0.5, 0.5, 0.5]},
            "thirdperson_righthand": {"rotation": [65, 30, 0], "scale": [0.45, 0.45, 0.45]},
            "ground": {"scale": [0.4, 0.4, 0.4]},
            "fixed": {"scale": [0.6, 0.6, 0.6]},
            "head": {"translation": [0, 12, 0], "scale": [0.8, 0.8, 0.8]}
        }
    }"##;
    let model_2d = r##"{
        "parent": "minecraft:item/generated",
        "textures": {"layer0": "testmod:item/badge"}
    }"##;

    let write_pack = |rel: &str, bytes: &[u8]| {
        let p = pack.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    };
    write_pack("assets/testmod/textures/item/medkit.png", &item_3d_tex);
    write_pack("assets/testmod/textures/item/badge.png", &badge_png);
    write_pack(
        "assets/testmod/models/item/medkit.json",
        model_3d.as_bytes(),
    );
    write_pack("assets/testmod/models/item/badge.json", model_2d.as_bytes());

    let assets = AssetPack::open_dir(&pack).unwrap();
    let baked_2d = assets
        .resolve_item("testmod:badge")
        .expect("2d item resolves without vanilla zip");
    let mesh_2d = ItemRenderMesh::from_baked_item(baked_2d, None);
    assert!(mesh_2d.total_quads > 100);
    let (sw, sh, _, _) = render_item_sheet(
        &mesh_2d,
        &ItemRenderConfig::default(),
        96,
        96,
        1,
        BgMode::Dark,
    );
    assert_eq!((sw, sh), (2 * 96 + 6, 2 * 96 + 6));
    assert_eq!(ItemView::parse("gui").unwrap(), ItemView::Gui);

    let sheet_png = tmp.path().join("medkit_sheet.png");
    let status = Command::new(bin)
        .args([
            "preview-item",
            "--item",
            "testmod:medkit",
            "--assets-dir",
            pack.to_str().unwrap(),
            "--width",
            "96",
            "--height",
            "96",
            "--ssaa",
            "1",
            "--out",
            sheet_png.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (w, h, _, rgb) = decode_png_info(&std::fs::read(&sheet_png).unwrap());
    assert_eq!((w, h), (2 * 96 + 6, 2 * 96 + 6));
    let red_px = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| p[0] > 120 && p[1] < 60 && p[2] < 60)
        .count();
    assert!(red_px > 200, "expected red 3D item pixels in sheet");

    let gui_png = tmp.path().join("badge_gui.png");
    let status = Command::new(bin)
        .args([
            "preview-item",
            "--item",
            "testmod:badge",
            "--assets-dir",
            pack.to_str().unwrap(),
            "--view",
            "gui",
            "--transparent",
            "--width",
            "96",
            "--height",
            "96",
            "--ssaa",
            "1",
            "--out",
            gui_png.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (gw, gh, gct, grgba) = decode_png_info(&std::fs::read(&gui_png).unwrap());
    assert_eq!((gw, gh), (96, 96));
    assert_eq!(gct, png::ColorType::Rgba);
    assert_eq!(grgba[3], 0);
    let blue_opaque = grgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] == 255 && p[2] > 140 && p[0] < 80)
        .count();
    assert!(
        blue_opaque > 300,
        "expected blue 2D generated item pixels in GUI view"
    );

    for view_name in [
        "firstperson",
        "thirdperson",
        "fp+3p",
        "ground",
        "fixed",
        "head",
    ] {
        let out_p = tmp.path().join(format!("item_{view_name}.png"));
        let status = Command::new(bin)
            .args([
                "preview-item",
                "--item",
                "testmod:medkit",
                "--assets-dir",
                pack.to_str().unwrap(),
                "--view",
                view_name,
                "--width",
                "160",
                "--height",
                "90",
                "--ssaa",
                "1",
                "--out",
                out_p.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(status.success(), "preview-item --view {view_name} failed");
        assert!(std::fs::metadata(&out_p).unwrap().len() > 200);
    }

    let turn_raw = tmp.path().join("item_turn.raw");
    let status = Command::new(bin)
        .args([
            "preview-item",
            "--item",
            "testmod:medkit",
            "--assets-dir",
            pack.to_str().unwrap(),
            "--turntable",
            "--duration",
            "0.25",
            "--fps",
            "24",
            "--width",
            "64",
            "--height",
            "64",
            "--out",
            turn_raw.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(std::fs::metadata(&turn_raw).unwrap().len(), 6 * 64 * 64 * 3);
}

#[test]
fn vehicle_overrides_emissives_camera_bone_scope_ads_passengers_floor_scale_ref_and_positioning() {
    let tmp = TempDir::new("vehicle_rig");
    let bin = env!("CARGO_BIN_EXE_mc-render");

    let vehicle_geo = r#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.test_tank",
                "texture_width": 64,
                "texture_height": 64
            },
            "bones": [
                {
                    "name": "hull",
                    "pivot": [0, 0, 0],
                    "cubes": [
                        {"origin": [-16, 0, -24], "size": [32, 14, 48], "uv": [0, 0]}
                    ],
                    "locators": {
                        "seat_driver": [0, 12, -8],
                        "scope_mount": [0, 22, -4]
                    }
                },
                {
                    "name": "turret",
                    "parent": "hull",
                    "pivot": [0, 14, 0],
                    "cubes": [
                        {"origin": [-10, 14, -10], "size": [20, 10, 20], "uv": [0, 0]}
                    ],
                    "locators": {
                        "gunner_pos": [0, 14, 4],
                        "camera_gunner": [0, 24, -10]
                    }
                },
                {
                    "name": "headlight",
                    "parent": "hull",
                    "pivot": [0, 10, -24],
                    "cubes": [
                        {"origin": [-12, 8, -25], "size": [24, 4, 2], "uv": [0, 0]}
                    ]
                },
                {
                    "name": "optional_cage",
                    "parent": "hull",
                    "pivot": [0, 14, 0],
                    "cubes": [
                        {"origin": [-18, 0, -26], "size": [36, 16, 4], "uv": [0, 0]}
                    ]
                },
                {
                    "name": "cage_child",
                    "parent": "optional_cage",
                    "pivot": [0, 20, -26],
                    "cubes": [
                        {"origin": [-8, 16, -28], "size": [16, 8, 2], "uv": [0, 0]}
                    ]
                },
                {
                    "name": "ground",
                    "pivot": [0, 0, 0],
                    "rotation": [0, 45, 0]
                },
                {
                    "name": "fixed",
                    "pivot": [0, 12, 0],
                    "rotation": [0, 90, 0]
                },
                {
                    "name": "iron_view",
                    "pivot": [0, 26, 20]
                }
            ]
        }]
    }"#;

    let scope_geo = r#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.scope",
                "texture_width": 16,
                "texture_height": 16
            },
            "bones": [
                {
                    "name": "scope_body",
                    "pivot": [0, 0, 0],
                    "cubes": [
                        {"origin": [-2, 0, -4], "size": [4, 4, 8], "uv": [0, 0]}
                    ],
                    "locators": {
                        "scope_view": [0, 2, 6]
                    }
                }
            ]
        }]
    }"#;

    let model = BedrockModel::parse(vehicle_geo.as_bytes(), None).unwrap();
    let scope_model = BedrockModel::parse(scope_geo.as_bytes(), None).unwrap();

    let mut ov = BedrockPoseOverrides::default();
    ov.hide_bones.insert("optional_cage".to_owned());
    ov.bone_rot.insert("turret".to_owned(), [0.0, 45.0, 0.0]);
    ov.bone_pos.insert("turret".to_owned(), [0.0, 4.0, 0.0]);

    let mut pose = BedrockPose::default();
    model.evaluate_pose_with_overrides(None, 0.0, None, 0.0, false, Some(&ov), &mut pose);
    assert!(!pose.visible[model.bone_index["optional_cage"]]);
    assert!(!pose.visible[model.bone_index["cage_child"]]);
    assert!(pose.visible[model.bone_index["turret"]]);

    let mut pose_rest = BedrockPose::default();
    model.evaluate_pose(None, 0.0, &mut pose_rest);
    let t_idx = model.bone_index["turret"];
    let (_, ry0, _) = pose_rest.world_mats[t_idx].apply_point(0.0, 1.0, 0.0);
    let (_, ry1, _) = pose.world_mats[t_idx].apply_point(0.0, 1.0, 0.0);
    assert!(
        (ry1 - ry0 - 0.25).abs() < 1e-5,
        "bone_pos Y+4px = +0.25 blocks"
    );

    let dark_tex = Arc::new(decode_png(&solid_png_bytes(16, 16, 200, 30, 30)).unwrap());
    let em_tex = Arc::new(decode_png(&solid_rgba_png_bytes(16, 16, [0, 255, 0, 255])).unwrap());
    let asm = WeaponAssembly {
        model: model.clone(),
        texture: Arc::clone(&dark_tex),
        attachments: vec![WeaponAttachment {
            target: "scope_mount".to_owned(),
            model: scope_model,
            texture: Arc::clone(&dark_tex),
            scale: 1.0,
            anchor: [0.0, 0.0, 0.0],
        }],
    };

    let cfg = WeaponRenderConfig::default();
    let ads_basis = asm
        .ads_camera_basis(&pose_rest, &cfg)
        .expect("scope_view ads");
    let main_iron = asm
        .model
        .first_person_camera(&pose_rest, true)
        .expect("main iron");
    assert!(
        (ads_basis.eye[2] - main_iron.eye[2]).abs() > 0.5,
        "mounted scope scope_view must take priority over main iron_view"
    );

    let mut em_bones = rustc_hash::FxHashSet::default();
    em_bones.insert("headlight".to_owned());
    let em_cfg = WeaponRenderConfig {
        emissive_bones: em_bones,
        emissive_texture: Some(Arc::clone(&em_tex)),
        floor: true,
        scale_ref: true,
        passengers: vec![PassengerSpec {
            target: "seat_driver".to_owned(),
            stance: PassengerStance::Sit,
        }],
        ..WeaponRenderConfig::default()
    };
    let pa = em_cfg.build_player_assets();
    let model_only = asm.bounds_at_config(&WeaponRenderConfig::default(), 0.0);
    let with_ref = asm.framing_bounds_at_config(&em_cfg, &pa, 0.0);
    assert!(
        with_ref.max_x >= model_only.max_x + 1.5,
        "scale-ref must sit cleanly outside model max_x"
    );

    let geo_file = tmp.write_file("tank.geo.json", vehicle_geo.as_bytes());
    let tex_file = tmp.write_file("tank.png", &solid_png_bytes(64, 64, 90, 110, 85));
    let em_file = tmp.write_file(
        "tank_em.png",
        &solid_rgba_png_bytes(64, 64, [255, 220, 40, 200]),
    );
    let out_fp3p = tmp.path().join("tank_fp3p.png");

    let status = Command::new(bin)
        .args([
            "preview-entity",
            "--geo",
            geo_file.to_str().unwrap(),
            "--texture",
            tex_file.to_str().unwrap(),
            "--emissive-bones",
            "headlight",
            "--emissive-texture",
            em_file.to_str().unwrap(),
            "--hide-bones",
            "optional_cage",
            "--bone-rot",
            "turret=0,35,0",
            "--bone-pos",
            "turret=0,1,0",
            "--camera-bone",
            "camera_gunner",
            "--passenger",
            "seat_driver:sit",
            "--passenger",
            "gunner_pos:stand",
            "--floor",
            "--scale-ref",
            "--view",
            "fp+3p",
            "--width",
            "320",
            "--height",
            "120",
            "--ssaa",
            "1",
            "--out",
            out_fp3p.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (w, h, _, rgb) = decode_png_info(&std::fs::read(&out_fp3p).unwrap());
    assert_eq!((w, h), (320, 120));
    let yellow_px = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| p[0] > 170 && p[1] > 140 && p[2] < 100)
        .count();
    assert!(
        yellow_px > 100,
        "expected emissive overlay pixels in vehicle render"
    );

    for v in ["ground", "fixed"] {
        let p = tmp.path().join(format!("tank_{v}.png"));
        let status = Command::new(bin)
            .args([
                "preview-entity",
                "--geo",
                geo_file.to_str().unwrap(),
                "--texture",
                tex_file.to_str().unwrap(),
                "--view",
                v,
                "--floor",
                "--width",
                "128",
                "--height",
                "96",
                "--ssaa",
                "1",
                "--out",
                p.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(status.success());
    }
}

#[test]
fn preview_scene_blueprint_entities_depth_occlusion_and_turntable() {
    let tmp = TempDir::new("scene_entities");
    let pack_dir = create_test_block_pack(&tmp);
    let assets = AssetPack::open_dir(&pack_dir).unwrap();
    let bin = env!("CARGO_BIN_EXE_mc-render");

    let cube_geo = r#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.unit_box",
                "texture_width": 16,
                "texture_height": 16
            },
            "bones": [{
                "name": "body",
                "pivot": [0, 0, 0],
                "cubes": [
                    {"origin": [-8, 0, -8], "size": [16, 16, 16], "uv": [0, 0]}
                ]
            }]
        }]
    }"#;
    tmp.write_file("box.geo.json", cube_geo.as_bytes());
    tmp.write_file("blue.png", &solid_png_bytes(16, 16, 20, 60, 240));
    tmp.write_file("green.png", &solid_png_bytes(16, 16, 30, 230, 50));

    let bp_json = r#"{
        "blocks": [
            {"x": 0, "y": 0, "z": 0, "id": "testmod:red_cube"},
            {"x": 1, "y": 0, "z": 0, "id": "testmod:red_cube"},
            {"x": -1, "y": 0, "z": 0, "id": "testmod:red_cube"},
            {"x": 0, "y": 1, "z": 0, "id": "testmod:red_cube"},
            {"x": 1, "y": 1, "z": 0, "id": "testmod:red_cube"},
            {"x": -1, "y": 1, "z": 0, "id": "testmod:red_cube"}
        ],
        "entities": [
            {
                "geo": "box.geo.json",
                "texture": "blue.png",
                "pos": [0.5, 0.5, -1.5],
                "scale": 0.8,
                "emissiveBones": ["body"]
            },
            {
                "geo": "box.geo.json",
                "texture": "green.png",
                "pos": [0.5, 0.5, 2.2],
                "scale": 0.6,
                "emissiveBones": ["body"]
            }
        ]
    }"#;
    let bp_path = tmp.write_file("scene.json", bp_json.as_bytes());
    let bp: SceneBlueprint = serde_json::from_str(bp_json).unwrap();
    let (scene, _) = build_scene_blueprint(Some(&assets), &bp, false).unwrap();
    let entities = load_blueprint_entities(&bp, Some(tmp.path())).unwrap();
    assert_eq!(entities.len(), 2);

    let cam_front = Camera {
        x: 0.5,
        y: 1.0,
        z: 5.0,
        yaw: 180.0,
        pitch: 0.0,
        fov: 50.0,
        width: 128,
        height: 96,
        night_vision: false,
        view_distance: Some(16),
    };
    let (_, rgb_front) = render_scene_frame_with_entities(
        &scene,
        Some(&assets),
        &entities,
        cam_front,
        Backdrop::Studio,
    );
    let green_front = rgb_front
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| p[1] > 180 && p[0] < 60 && p[2] < 80)
        .count();
    let blue_front = rgb_front
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| p[2] > 180 && p[0] < 60 && p[1] < 90)
        .count();
    assert!(
        green_front > 150,
        "green entity in front of wall must be visible"
    );
    assert_eq!(
        blue_front, 0,
        "blue entity behind red wall must be occluded"
    );

    let turn_raw = tmp.path().join("scene_turn.raw");
    let status = Command::new(bin)
        .args([
            "preview-scene",
            "--scene",
            bp_path.to_str().unwrap(),
            "--assets-dir",
            pack_dir.to_str().unwrap(),
            "--turntable",
            "--duration",
            "0.2",
            "--fps",
            "20",
            "--width",
            "64",
            "--height",
            "64",
            "--out",
            turn_raw.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(std::fs::metadata(&turn_raw).unwrap().len(), 4 * 64 * 64 * 3);
}

fn synthetic_tacz_gun_geo() -> &'static str {
    r#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.test_gun", "texture_width": 64, "texture_height": 64},
            "bones": [
                {"name": "root", "pivot": [0, 0, 0]},
                {"name": "gun", "parent": "root", "pivot": [0, 8, 0], "cubes": [
                    {"origin": [-1, 7, -8], "size": [2, 2, 14], "uv": [0, 0]}
                ]},
                {"name": "magazine", "parent": "gun", "pivot": [0, 5, 0]},
                {"name": "mag_standard", "parent": "magazine", "pivot": [0, 5, 0], "cubes": [
                    {"origin": [-1, 2, -1], "size": [2, 4, 2], "uv": [0, 16]}
                ]},
                {"name": "mag_extended_1", "parent": "magazine", "pivot": [0, 5, 0], "cubes": [
                    {"origin": [-1, 0, -1], "size": [2, 6, 2], "uv": [8, 16]}
                ]},
                {"name": "bullet_in_mag", "parent": "magazine", "pivot": [0, 6, 0], "cubes": [
                    {"origin": [-0.5, 6, -0.5], "size": [1, 1, 2], "uv": [16, 16]}
                ]},
                {"name": "bullet_chain", "parent": "gun", "pivot": [0, 7, 0], "cubes": [
                    {"origin": [-1, 7, -1], "size": [2, 1, 2], "uv": [16, 20]}
                ]},
                {"name": "bullet_in_barrel", "parent": "gun", "pivot": [0, 8, -2], "cubes": [
                    {"origin": [-0.5, 8, -3], "size": [1, 1, 2], "uv": [24, 16]}
                ]},
                {"name": "additional_magazine", "parent": "gun", "pivot": [0, 5, 0]},
                {"name": "sight", "parent": "gun", "pivot": [0, 9, 0], "cubes": [
                    {"origin": [-0.5, 9, -2], "size": [1, 2, 1], "uv": [0, 24]}
                ]},
                {"name": "sight_folded", "parent": "gun", "pivot": [0, 9, 0], "cubes": [
                    {"origin": [-0.5, 9, -2], "size": [1, 1, 2], "uv": [4, 24]}
                ]},
                {"name": "lefthand_pos", "parent": "root", "pivot": [0, 8, 0], "cubes": [
                    {"origin": [-8, 8, -2], "size": [4, 12, 4], "uv": [0, 32]}
                ]},
                {"name": "righthand_pos", "parent": "root", "pivot": [0, 8, 0], "cubes": [
                    {"origin": [4, 8, -2], "size": [4, 12, 4], "uv": [16, 32]}
                ]},
                {"name": "idle_view", "parent": "root", "pivot": [3, 12, 14]},
                {"name": "iron_view", "parent": "root", "pivot": [0, 10, 12]},
                {"name": "thirdperson_hand", "parent": "root", "pivot": [0, 7, 4]}
            ]
        }]
    }"#
}

fn synthetic_tacz_gun_anim() -> &'static str {
    r#"{
        "format_version": "1.8.0",
        "animations": {
            "static_idle": {
                "loop": true,
                "animation_length": 0.04,
                "bones": {
                    "lefthand_pos": {"position": [2, -6, -4], "rotation": [90, 0, 0]},
                    "righthand_pos": {"position": [-2, -6, 4], "rotation": [90, 0, 0]}
                }
            },
            "idle": {
                "loop": true,
                "animation_length": 2.0,
                "bones": {"root": {"position": {"0.0": [0, 0, 0], "1.0": [0, 0.2, 0], "2.0": [0, 0, 0]}}}
            },
            "walk_forward": {
                "loop": true,
                "animation_length": 1.0,
                "bones": {"root": {"position": {"0.0": [0, 0, 0], "0.5": [0.8, -0.5, 0], "1.0": [0, 0, 0]}}}
            },
            "walk_aiming": {
                "loop": true,
                "animation_length": 1.0,
                "bones": {"root": {"position": {"0.0": [0, 0, 0], "0.5": [0.2, -0.1, 0], "1.0": [0, 0, 0]}}}
            },
            "run_start": {
                "animation_length": 0.25,
                "bones": {"root": {"rotation": {"0.0": [0, 0, 0], "0.25": [0, -25, 15]}}}
            },
            "run": {
                "loop": true,
                "animation_length": 0.8,
                "bones": {"root": {"rotation": {"0.0": [0, -25, 15], "0.4": [4, -22, 18], "0.8": [0, -25, 15]}}}
            },
            "run_hold": {
                "loop": true,
                "animation_length": 0.25,
                "bones": {"root": {"rotation": [0, -25, 15]}}
            },
            "run_end": {
                "animation_length": 0.3,
                "bones": {"root": {"rotation": {"0.0": [0, -25, 15], "0.3": [0, 0, 0]}}}
            },
            "reload_empty": {
                "animation_length": 2.0,
                "bones": {
                    "root": {"rotation": {"0.0": [0, 0, 0], "0.5": [0, 0, -20], "2.0": [0, 0, 0]}},
                    "additional_magazine": {"position": {"0.0": [-4, -4, 0], "1.0": [0, 0, 0], "2.0": [0, 0, 0]}}
                }
            },
            "shoot": {
                "animation_length": 0.3,
                "bones": {"root": {"position": {"0.0": [0, 0, 1.5], "0.3": [0, 0, 0]}}}
            }
        }
    }"#
}

fn synthetic_default_rifle_anim() -> &'static str {
    r#"{
        "format_version": "1.8.0",
        "animations": {
            "slide": {
                "animation_length": 0.5,
                "bones": {"root": {"rotation": {"0.0": [0, 0, 0], "0.5": [0, 0, 55]}}}
            },
            "slide_idle": {
                "loop": true,
                "animation_length": 1.0,
                "bones": {"root": {"rotation": [0, 0, 55]}}
            },
            "slide_back": {
                "animation_length": 0.4,
                "bones": {"root": {"rotation": {"0.0": [0, 0, 55], "0.4": [0, 0, 0]}}}
            },
            "ADS_up": {
                "animation_length": 0.4,
                "bones": {"root": {"rotation": {"0.0": [0, 0, 0], "0.2": [0, 0, 5], "0.4": [0, 0, 0]}}}
            },
            "ADS_down": {
                "animation_length": 0.4,
                "bones": {"root": {"rotation": {"0.0": [0, 0, 0], "0.2": [0, 0, 2], "0.4": [0, 0, 0]}}}
            }
        }
    }"#
}

fn synthetic_player_anim() -> &'static str {
    r#"{
        "format_version": "1.8.0",
        "animations": {
            "hold_upper": {"loop": true, "animation_length": 1.0, "bones": {"rightArm": {"rotation": [-80, 0, 0]}, "leftArm": {"rotation": [-80, 30, 0]}}},
            "hold_lower": {"loop": true, "animation_length": 1.0, "bones": {"rightLeg": {"rotation": [5, 0, 0]}, "leftLeg": {"rotation": [-5, 0, 0]}}},
            "walk_upper": {"loop": true, "animation_length": 1.0, "bones": {"rightArm": {"rotation": [-78, 0, 0]}, "leftArm": {"rotation": [-78, 30, 0]}}},
            "walk_lower": {"loop": true, "animation_length": 1.0, "bones": {"rightLeg": {"rotation": {"0.0": [25, 0, 0], "0.5": [-25, 0, 0], "1.0": [25, 0, 0]}}, "leftLeg": {"rotation": {"0.0": [-25, 0, 0], "0.5": [25, 0, 0], "1.0": [-25, 0, 0]}}}},
            "crouch_lower": {"loop": true, "animation_length": 1.0, "bones": {"body": {"position": [0, -2, 0]}, "rightLeg": {"rotation": [20, 0, 0]}, "leftLeg": {"rotation": [-10, 0, 0]}}},
            "crouch_walk_lower": {"loop": true, "animation_length": 1.0, "bones": {"body": {"position": [0, -2, 0]}, "rightLeg": {"rotation": [30, 0, 0]}, "leftLeg": {"rotation": [-20, 0, 0]}}},
            "crouch_walk_upper": {"loop": true, "animation_length": 1.0, "bones": {"torso": {"rotation": [15, 0, 0]}, "rightArm": {"rotation": [-85, 0, 0]}}},
            "run_upper": {"loop": true, "animation_length": 0.8, "bones": {"rightArm": {"rotation": [-50, -25, 0]}}},
            "run_lower": {"loop": true, "animation_length": 0.8, "bones": {"rightLeg": {"rotation": [40, 0, 0]}, "leftLeg": {"rotation": [-40, 0, 0]}}},
            "aim_upper": {"loop": true, "animation_length": 1.0, "bones": {"rightArm": {"rotation": [-90, 0, 0]}, "leftArm": {"rotation": [-90, 35, 0]}}},
            "ride_lower": {"loop": true, "animation_length": 1.0, "bones": {"rightLeg": {"rotation": [-78, -12, 10]}, "leftLeg": {"rotation": [-78, 12, -10]}}},
            "reload_upper": {"loop": false, "animation_length": 2.0, "bones": {"rightArm": {"rotation": [-60, 10, 0]}, "leftArm": {"rotation": [-110, 20, 0]}}},
            "melee_upper": {"loop": false, "animation_length": 0.6, "bones": {"rightArm": {"rotation": [-40, 30, 0]}}},
            "melee_2_upper": {"loop": false, "animation_length": 0.6, "bones": {"rightArm": {"rotation": [-120, -20, 0]}}},
            "melee_3_upper": {"loop": false, "animation_length": 0.6, "bones": {"rightArm": {"rotation": [-70, 45, 0]}}},
            "normal_fire_upper": {"loop": false, "animation_length": 0.3, "bones": {"rightArm": {"rotation": [-95, 0, 0]}}},
            "aim_fire_upper": {"loop": false, "animation_length": 0.3, "bones": {"rightArm": {"rotation": [-98, 0, 0]}}},
            "lie": {"loop": true, "animation_length": 1.0, "bones": {"body": {"position": [0, 0, -2]}, "head": {"rotation": [-77.5, 0, 0]}, "rightArm": {"rotation": [179.5, 0, 0]}, "leftArm": {"rotation": [170, 0, -30]}, "rightLeg": {"rotation": [-10, 0, 0]}, "leftLeg": {"rotation": [-10, 0, 0]}}},
            "lie_move": {"loop": true, "animation_length": 1.0, "bones": {"body": {"position": [0, 0, -2]}, "head": {"rotation": [-77.5, 0, 0]}, "rightArm": {"rotation": [175, 20, 0]}, "leftArm": {"rotation": [175, -10, -30]}, "rightLeg": {"rotation": [-15, 0, 0]}, "leftLeg": {"rotation": [-5, 0, 0]}}},
            "lie_aim": {"loop": true, "animation_length": 1.0, "bones": {"body": {"position": [0, 0, -2]}, "head": {"rotation": [-77.5, 0, 0]}, "rightArm": {"rotation": [179.9, 10, 0]}, "leftArm": {"rotation": [173, 0, -35]}, "rightLeg": {"rotation": [-10, 0, 0]}, "leftLeg": {"rotation": [-10, 0, 0]}}}
        }
    }"#
}

#[test]
fn the_second_magazine_is_whole_while_a_clip_shrinks_the_first() {
    let model = BedrockModel::parse(synthetic_tacz_gun_geo().as_bytes(), None).unwrap();
    let anims = BedrockAnimationSet::parse(
        br#"{
        "format_version": "1.8.0",
        "animations": {"swap": {"animation_length": 1.0, "bones": {
            "magazine": {"scale": [0, 0, 0]},
            "additional_magazine": {"position": [1, 0, 0]}
        }}}
    }"#,
    )
    .unwrap();
    let mut pose = BedrockPose::default();
    model.evaluate_pose(anims.clips.get("swap"), 0.5, &mut pose);
    GunState {
        ammo: 5,
        ..GunState::default()
    }
    .apply_visibility(&model, &BedrockPoseOverrides::default(), &mut pose);

    let held = |name: &str| pose.in_magazine[model.bone_index[name]];
    assert!(!pose.visible[model.bone_index["mag_standard"]]);
    assert!(pose.visible[model.bone_index["additional_magazine"]]);
    assert!(held("mag_standard").is_some());
    assert!(held("bullet_in_mag").is_some());
    assert!(held("mag_extended_1").is_none());
    assert!(held("gun").is_none());
}

#[test]
fn tacz_gun_state_visibility_and_placeholder_skip() {
    let model = BedrockModel::parse(synthetic_tacz_gun_geo().as_bytes(), None).unwrap();
    let anims = BedrockAnimationSet::parse(synthetic_tacz_gun_anim().as_bytes()).unwrap();
    let overrides = BedrockPoseOverrides::default();
    let mut pose = BedrockPose::default();

    let empty_state = GunState {
        ammo: 0,
        has_bullet_in_barrel: false,
        extended_mag_level: 0,
        ..GunState::default()
    };
    model.evaluate_pose(anims.clips.get("idle"), 0.5, &mut pose);
    empty_state.apply_visibility(&model, &overrides, &mut pose);

    assert!(!pose.visible[model.bone_index["bullet_in_barrel"]]);
    assert!(!pose.visible[model.bone_index["bullet_in_mag"]]);
    assert!(!pose.visible[model.bone_index["bullet_chain"]]);
    assert!(!pose.visible[model.bone_index["additional_magazine"]]);
    assert!(pose.visible[model.bone_index["mag_standard"]]);
    assert!(!pose.visible[model.bone_index["mag_extended_1"]]);
    assert!(pose.visible[model.bone_index["sight"]]);
    assert!(!pose.visible[model.bone_index["sight_folded"]]);
    assert!(pose.skip_self_quads[model.bone_index["lefthand_pos"]]);
    assert!(pose.skip_self_quads[model.bone_index["righthand_pos"]]);
    assert!(pose.visible[model.bone_index["lefthand_pos"]]);

    let loaded_state = GunState {
        ammo: 5,
        has_bullet_in_barrel: true,
        extended_mag_level: 1,
        has_scope: true,
        ..GunState::default()
    };
    model.evaluate_pose(anims.clips.get("reload_empty"), 0.8, &mut pose);
    loaded_state.apply_visibility(&model, &overrides, &mut pose);

    assert!(pose.visible[model.bone_index["bullet_in_barrel"]]);
    assert!(pose.visible[model.bone_index["bullet_in_mag"]]);
    assert!(pose.visible[model.bone_index["bullet_chain"]]);
    assert!(pose.visible[model.bone_index["additional_magazine"]]);
    assert!(!pose.visible[model.bone_index["mag_standard"]]);
    assert!(pose.visible[model.bone_index["mag_extended_1"]]);
    assert!(!pose.visible[model.bone_index["sight"]]);
    assert!(pose.visible[model.bone_index["sight_folded"]]);
}

#[test]
fn tacz_1p_state_machine_slide_reload_and_default_fallback() {
    let primary = BedrockAnimationSet::parse(synthetic_tacz_gun_anim().as_bytes()).unwrap();
    let defaults = BedrockAnimationSet::parse(synthetic_default_rifle_anim().as_bytes()).unwrap();
    let merged = merge_default_animations(&primary, &defaults);
    assert!(merged.clips.contains_key("slide"));
    assert!(merged.clips.contains_key("slide_idle"));
    assert!(merged.clips.contains_key("ADS_up"));
    assert_eq!(merged.clips["walk_forward"].length, 1.0);

    let tp = PlayerAnimationSet::parse(synthetic_player_anim().as_bytes()).unwrap();
    let sc_json = r#"{
        "initial_ammo": 0,
        "max_ammo": 1,
        "open_bolt": true,
        "can_slide": true,
        "reload_feed_empty": 1.2,
        "steps": [
            {"label": "reload_0", "duration": 2.1, "action": "reload_empty"},
            {"label": "after_reload", "duration": 0.4, "move": "idle"},
            {"label": "crouch_walk", "duration": 1.2, "move": "forward", "crouch": true},
            {"label": "aim_walk", "duration": 1.0, "move": "forward", "aim": true}
        ]
    }"#;
    let sc = WeaponScenario::parse(sc_json.as_bytes(), None).unwrap();
    let tl = ScenarioTimeline::simulate(&sc, GunState::default(), &merged, Some(&tp));

    let early_reload = tl.frame_at(0.6);
    assert_eq!(early_reload.gun_state.ammo, 0);
    assert!(early_reload.fp_samples.contains_key("additional_magazine"));

    let late_reload = tl.frame_at(1.5);
    assert_eq!(late_reload.gun_state.ammo, 1);
    assert!(late_reload.fp_samples.contains_key("additional_magazine"));

    let post_reload = tl.frame_at(2.35);
    assert_eq!(post_reload.gun_state.ammo, 1);
    assert!(!post_reload.fp_samples.contains_key("additional_magazine"));

    let crouch_frame = tl.frame_at(3.3);
    let root_q = crouch_frame.fp_samples["root"].rot_quat;
    assert!(
        root_q[2].abs() > 0.35,
        "crouch with can_slide=true should apply slide cant on root, got {root_q:?}"
    );

    let aim_frame = tl.frame_at(4.5);
    assert!(
        aim_frame.aim_blend > 0.9,
        "aim step should smoothly reach aim_blend > 0.9, got {}",
        aim_frame.aim_blend
    );

    let mut no_slide_sc = sc.clone();
    no_slide_sc.gun_data.can_slide = false;
    let tl_no_slide =
        ScenarioTimeline::simulate(&no_slide_sc, GunState::default(), &merged, Some(&tp));
    let crouch_no_slide = tl_no_slide.frame_at(3.3);
    let q_ns = crouch_no_slide
        .fp_samples
        .get("root")
        .map_or([0.0, 0.0, 0.0, 1.0], |s| s.rot_quat);
    assert!(
        q_ns[2].abs() < 0.05,
        "crouch with can_slide=false must not apply slide cant, got {q_ns:?}"
    );
}

#[test]
fn third_person_vanilla_prone_pose_catches_double_flip() {
    let tp = PlayerAnimationSet::parse(synthetic_player_anim().as_bytes()).unwrap();
    let lie_clip = tp.clips.get("lie").unwrap();
    let pose_fixed =
        evaluate_player_pose_with_stance(VanillaStance::Prone, Some(lie_clip), None, 0.0);
    let (_, head_y, head_z) = pose_fixed.head.apply_point(0.0, -0.25, 0.0);
    let (_, foot_y, foot_z) = pose_fixed.right_leg.apply_point(0.0, 0.75, 0.0);
    assert!(
        head_z < foot_z - 0.5,
        "prone head should extend forward (-Z) of feet: head_z={head_z}, foot_z={foot_z}"
    );
    assert!(
        (head_y - foot_y).abs() < 0.6,
        "fixed prone clip should lie horizontally: head_y={head_y}, foot_y={foot_y}"
    );

    let buggy_json = r#"{
        "format_version": "1.8.0",
        "animations": {
            "lie": {
                "loop": true,
                "animation_length": 1.0,
                "bones": {
                    "body": {"position": [0, -10.5, 4], "rotation": [86, 0, 0]},
                    "rightLeg": {"rotation": [6, 0, 12]}
                }
            }
        }
    }"#;
    let buggy_tp = PlayerAnimationSet::parse(buggy_json.as_bytes()).unwrap();
    let pose_buggy = evaluate_player_pose_with_stance(
        VanillaStance::Prone,
        buggy_tp.clips.get("lie"),
        None,
        0.0,
    );
    let (_, b_head_y, _) = pose_buggy.head.apply_point(0.0, -0.25, 0.0);
    let (_, b_foot_y, _) = pose_buggy.right_leg.apply_point(0.0, 0.75, 0.0);
    assert!(
        b_foot_y > b_head_y + 0.5,
        "buggy double-rotated lie clip must invert feet above head: head_y={b_head_y}, foot_y={b_foot_y}"
    );
}

#[test]
fn fp_hands_default_outer_layer_and_cli_scenario_e2e() {
    let steve = default_steve_skin();
    let mut sleeve_px = 0usize;
    for y in 48..64 {
        for x in 48..64 {
            if steve.pix[y * steve.w + x].a > 0 {
                sleeve_px += 1;
            }
        }
    }
    assert!(
        sleeve_px > 0,
        "default Steve skin must include outer sleeve pixels"
    );

    let assets = PlayerRenderAssets::from_appearance(&CharacterAppearance::default());
    assert!(
        assets.rig.include_overlays,
        "player rig must render outer skin layer by default"
    );

    let tmp = TempDir::new("cli_tacz_scenario");
    let geo_path = tmp.write_file("gun.geo.json", synthetic_tacz_gun_geo().as_bytes());
    let tex_path = tmp.write_file("gun.png", &solid_png_bytes(64, 64, 110, 120, 130));
    let anim_path = tmp.write_file("gun.animation.json", synthetic_tacz_gun_anim().as_bytes());
    let def_anim_path = tmp.write_file(
        "rifle_default.animation.json",
        synthetic_default_rifle_anim().as_bytes(),
    );
    let pa_path = tmp.write_file(
        "gun.player_animation.json",
        synthetic_player_anim().as_bytes(),
    );
    let data_path = tmp.write_file(
        "gun_data.json",
        br#"{"ammo_amount": 1, "bolt": "open_bolt", "can_slide": true, "aim_time": 0.2, "reload": {"feed": {"empty": 1.0}}}"#,
    );
    let sc_path = tmp.write_file(
        "scenario.json",
        br#"{
            "initial_ammo": 0,
            "steps": [
                {"label": "reload", "duration": 1.2, "action": "reload_empty"},
                {"label": "walk", "duration": 0.6, "move": "forward"},
                {"label": "lie", "duration": 0.6, "lie": true},
                {"label": "ride", "duration": 0.6, "ride": true}
            ]
        }"#,
    );

    let gd = GunDataParams::parse(&std::fs::read(&data_path).unwrap()).unwrap();
    assert!(gd.can_slide);
    assert!(gd.open_bolt);

    let bin = env!("CARGO_BIN_EXE_mc-render");
    let sheet_png = tmp.path().join("scenario_sheet.png");
    let status = Command::new(bin)
        .args([
            "preview-weapon",
            "--geo",
            geo_path.to_str().unwrap(),
            "--texture",
            tex_path.to_str().unwrap(),
            "--anim",
            anim_path.to_str().unwrap(),
            "--default-anim",
            def_anim_path.to_str().unwrap(),
            "--gun-data",
            data_path.to_str().unwrap(),
            "--player-anim",
            pa_path.to_str().unwrap(),
            "--scenario",
            sc_path.to_str().unwrap(),
            "--view",
            "fp+3p",
            "--hands",
            "--width",
            "160",
            "--height",
            "90",
            "--ssaa",
            "1",
            "--out",
            sheet_png.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let (sw, sh, _, _) = decode_png_info(&std::fs::read(&sheet_png).unwrap());
    assert!(sw >= 320 && sh >= 180);

    let raw_video = tmp.path().join("scenario.raw");
    let status2 = Command::new(bin)
        .args([
            "preview-weapon",
            "--geo",
            geo_path.to_str().unwrap(),
            "--texture",
            tex_path.to_str().unwrap(),
            "--anim",
            anim_path.to_str().unwrap(),
            "--default-anim",
            def_anim_path.to_str().unwrap(),
            "--gun-data",
            data_path.to_str().unwrap(),
            "--player-anim",
            pa_path.to_str().unwrap(),
            "--scenario",
            sc_path.to_str().unwrap(),
            "--view",
            "firstperson",
            "--hands",
            "--fps",
            "10",
            "--width",
            "64",
            "--height",
            "36",
            "--ssaa",
            "1",
            "--out",
            raw_video.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status2.success());
    assert_eq!(
        std::fs::metadata(&raw_video).unwrap().len(),
        30 * 64 * 36 * 3
    );

    let model = BedrockModel::parse(synthetic_tacz_gun_geo().as_bytes(), None).unwrap();
    let tex = Arc::new(decode_png(&solid_png_bytes(64, 64, 110, 120, 130)).unwrap());
    let assembly = WeaponAssembly {
        model,
        texture: tex,
        attachments: Vec::new(),
    };
    let primary = BedrockAnimationSet::parse(synthetic_tacz_gun_anim().as_bytes()).unwrap();
    let defaults = BedrockAnimationSet::parse(synthetic_default_rifle_anim().as_bytes()).unwrap();
    let merged = merge_default_animations(&primary, &defaults);
    let tp = PlayerAnimationSet::parse(synthetic_player_anim().as_bytes()).unwrap();
    let sc = WeaponScenario::parse(&std::fs::read(&sc_path).unwrap(), Some(&gd)).unwrap();
    let tl = Arc::new(ScenarioTimeline::simulate(
        &sc,
        GunState::default(),
        &merged,
        Some(&tp),
    ));
    let cfg = WeaponRenderConfig {
        hands: true,
        scenario: Some(Arc::clone(&tl)),
        ..WeaponRenderConfig::default()
    };
    let (cw, ch, _, is_rgba) = render_weapon_scenario_sheet(
        &assembly,
        &cfg,
        &tl,
        WeaponView::ThirdPerson,
        96,
        96,
        1,
        BgMode::Dark,
    );
    assert!(!is_rgba);
    assert!(cw >= 384 && ch >= 96);
}

#[test]
fn third_person_prone_exit_does_not_bleed_into_upright_stance() {
    let primary = BedrockAnimationSet::parse(synthetic_tacz_gun_anim().as_bytes()).unwrap();
    let tp = PlayerAnimationSet::parse(synthetic_player_anim().as_bytes()).unwrap();
    let scenario_json = br#"{
        "steps": [
            {"label": "stand", "duration": 0.4},
            {"label": "lie", "duration": 0.6, "lie": true},
            {"label": "ride", "duration": 0.6, "ride": true}
        ]
    }"#;
    let sc = WeaponScenario::parse(scenario_json, None).unwrap();
    let tl = ScenarioTimeline::simulate(&sc, GunState::default(), &primary, Some(&tp));
    let right_after_exit = tl.frame_at(1.05);
    assert_eq!(right_after_exit.stance, VanillaStance::Riding);
    let (_, hand_y, _) = right_after_exit
        .player_pose
        .right_arm
        .apply_point(0.0, 0.55, 0.0);
    let (_, shoulder_y, _) = right_after_exit
        .player_pose
        .right_arm
        .apply_point(0.0, 0.0, 0.0);
    assert!(
        hand_y <= shoulder_y + 0.35,
        "exiting prone into riding must not flip right arm skyward: hand_y={hand_y}, shoulder_y={shoulder_y}"
    );
}

#[test]
fn third_person_once_upper_fades_from_loop_upper_not_default_zero() {
    let primary = BedrockAnimationSet::parse(synthetic_tacz_gun_anim().as_bytes()).unwrap();
    let tp = PlayerAnimationSet::parse(synthetic_player_anim().as_bytes()).unwrap();
    let scenario_json = br#"{
        "initial_ammo": 0,
        "skip_draw": true,
        "steps": [
            {"label": "idle", "duration": 0.4},
            {"label": "reload", "duration": 1.0, "action": "reload_empty", "ammo": 0}
        ]
    }"#;
    let sc = WeaponScenario::parse(scenario_json, None).unwrap();
    let tl = ScenarioTimeline::simulate(&sc, GunState::default(), &primary, Some(&tp));
    let at_reload_start = tl.frame_at(0.41);
    let (_, hand_y, hand_z) = at_reload_start
        .player_pose
        .right_arm
        .apply_point(0.0, -0.55, 0.0);
    let (_, shoulder_y, shoulder_z) = at_reload_start
        .player_pose
        .right_arm
        .apply_point(0.0, 0.0, 0.0);
    assert!(
        (hand_z - shoulder_z).abs() > 0.25 && (hand_y - shoulder_y).abs() < 0.35,
        "starting reload_upper must blend from raised hold_upper rather than dangling arms at zero: hand=({hand_y},{hand_z}), shoulder=({shoulder_y},{shoulder_z})"
    );
}

#[test]
fn third_person_once_upper_chained_during_fade_out_never_drops_arms() {
    let primary = BedrockAnimationSet::parse(synthetic_tacz_gun_anim().as_bytes()).unwrap();
    let tp = PlayerAnimationSet::parse(synthetic_player_anim().as_bytes()).unwrap();
    let scenario_json = br#"{
        "initial_ammo": 1,
        "skip_draw": true,
        "steps": [
            {"label": "shoot", "duration": 0.45, "action": "shoot"},
            {"label": "reload", "duration": 0.8, "action": "reload_empty", "ammo": 0}
        ]
    }"#;
    let sc = WeaponScenario::parse(scenario_json, None).unwrap();
    let tl = ScenarioTimeline::simulate(&sc, GunState::default(), &primary, Some(&tp));
    for t_ms in (0..800).step_by(20) {
        let f = tl.frame_at(t_ms as f64 / 1000.0);
        let (_, hand_y, hand_z) = f.player_pose.right_arm.apply_point(0.0, -0.55, 0.0);
        let (_, shoulder_y, shoulder_z) = f.player_pose.right_arm.apply_point(0.0, 0.0, 0.0);
        assert!(
            (hand_z - shoulder_z).abs() > 0.20 && (hand_y - shoulder_y).abs() < 0.40,
            "at t={t_ms}ms chained once_upper dropped right arm: hand=({hand_y},{hand_z}), shoulder=({shoulder_y},{shoulder_z})"
        );
    }
}
