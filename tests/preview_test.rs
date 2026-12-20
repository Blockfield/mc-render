use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mc_render::assets::{AssetPack, Mips, TexImage, Texel, decode_png};
use mc_render::bedrock::{
    BedrockAnimationSet, BedrockModel, BedrockPose, is_default_additive_clip,
};
use mc_render::math::Affine3x4;
use mc_render::player::{PlayerAnimationSet, PlayerRig, default_steve_skin, evaluate_player_pose};
use mc_render::preview::{
    BgMode, FrameScratch, MeshRenderer, PlayerRenderAssets, SceneBlueprint, ViewScratch,
    WeaponAssembly, WeaponAttachment, WeaponRenderConfig, WeaponView, build_block_preview_scene,
    build_scene_blueprint, encode_rgb_png, render_scene_contact_sheet, render_weapon_contact_sheet,
    render_weapon_filmstrip, render_weapon_video,
};
use mc_render::renderer::{Backdrop, Camera, render_rgb_with_backdrop};
use mc_render::sky::Environment;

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
        .chunks_exact(3)
        .zip(rgb_hands.chunks_exact(3))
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
