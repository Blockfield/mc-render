use std::io::{Cursor, Write};
use std::path::PathBuf;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use flate2::Compression;
use flate2::write::ZlibEncoder;
use mc_render::assets::AssetPack;
use mc_render::renderer::{Camera, render_png, render_png_env};
use mc_render::sky::{Environment, Weather};
use mc_render::worker::run_stdio_loop;
use mc_render::world::load_world;
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

fn make_solid_png(r: u8, g: u8, b: u8, a: u8) -> Vec<u8> {
    make_texture_png(&[r, g, b, a].repeat(16 * 16))
}

fn make_texture_png(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, 16, 16);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().unwrap();
    w.write_image_data(data).unwrap();
    drop(w);
    out
}

fn build_test_assets_zip() -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    let opts = SimpleFileOptions::default();

    let files: &[(&str, Vec<u8>)] = &[
        (
            "assets/minecraft/blockstates/stone.json",
            br#"{"variants":{"":{"model":"minecraft:block/stone"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/cube_all.json",
            br##"{
                "elements":[{
                    "from":[0,0,0],"to":[16,16,16],
                    "faces":{
                        "down":{"texture":"#all"},"up":{"texture":"#all"},
                        "north":{"texture":"#all"},"south":{"texture":"#all"},
                        "west":{"texture":"#all"},"east":{"texture":"#all"}
                    }
                }]
            }"##
            .to_vec(),
        ),
        (
            "assets/minecraft/models/block/stone.json",
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/stone"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/blockstates/red_concrete.json",
            br#"{"variants":{"":{"model":"minecraft:block/red_concrete"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/red_concrete.json",
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/red_concrete"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/blockstates/oak_slab.json",
            br#"{"variants":{"type=bottom":{"model":"minecraft:block/oak_slab"},"type=top":{"model":"minecraft:block/oak_slab","x":180,"uvlock":true}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/oak_slab.json",
            br##"{
                "textures":{"all":"minecraft:block/oak_planks"},
                "elements":[{
                    "from":[0,0,0],"to":[16,8,16],
                    "faces":{
                        "down":{"texture":"#all"},"up":{"texture":"#all"},
                        "north":{"texture":"#all"},"south":{"texture":"#all","cullface":"south"},
                        "west":{"texture":"#all"},"east":{"texture":"#all"}
                    }
                }]
            }"##.to_vec(),
        ),
        (
            "assets/minecraft/textures/block/stone.png",
            make_solid_png(128, 128, 128, 255),
        ),
        (
            "assets/minecraft/textures/block/red_concrete.png",
            make_solid_png(200, 40, 40, 255),
        ),
        (
            "assets/minecraft/textures/block/oak_planks.png",
            make_solid_png(168, 134, 80, 255),
        ),
        (
            "assets/minecraft/textures/block/water_still.png",
            make_solid_png(220, 220, 220, 170),
        ),
    ];

    for (name, data) in files {
        zw.start_file(*name, opts).unwrap();
        zw.write_all(data).unwrap();
    }
    zw.finish().unwrap();
    buf.into_inner()
}

// Minimal NBT writer helpers for synthetic Anvil .mca fixtures.
fn nbt_write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u16).to_be_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn nbt_tag_header(out: &mut Vec<u8>, tag: u8, name: &str) {
    out.push(tag);
    nbt_write_str(out, name);
}

fn make_single_chunk_mca(nbt: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(nbt).unwrap();
    let compressed = enc.finish().unwrap();
    let payload_len = compressed.len() + 1;
    let total_chunk = 4 + payload_len;
    let sectors = total_chunk.div_ceil(4096);

    let mut mca = vec![0u8; 8192 + sectors * 4096];
    // Chunk (0, 0) at sector offset 2.
    mca[0] = 0;
    mca[1] = 0;
    mca[2] = 2;
    mca[3] = sectors as u8;

    let st = 8192;
    mca[st..st + 4].copy_from_slice(&(payload_len as u32).to_be_bytes());
    mca[st + 4] = 2; // zlib
    mca[st + 5..st + 5 + compressed.len()].copy_from_slice(&compressed);
    mca
}

fn build_synthetic_world_zip(path: &PathBuf) {
    // Build chunk (0,0) with section Y=4 (y=64..79):
    // - y=64 (ly=0): stone floor
    // - y=65 (ly=1, x=4, z=4): barrier (invisible)
    // - y=65 (ly=1, x=5, z=5): oak_slab[type=bottom]
    // - y=65 (ly=1, x=6..7, z=6..7): water[level=0]
    // - y=66 (ly=2, x=5, z=5): light[level=15]
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_header(&mut nbt, 3, "xPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 3, "zPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());

    // sections list (1 compound)
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&1i32.to_be_bytes());
    {
        nbt_tag_header(&mut nbt, 1, "Y");
        nbt.push(4);
        nbt_tag_header(&mut nbt, 10, "block_states");
        {
            // palette: 0=air, 1=stone, 2=barrier, 3=oak_slab, 4=water, 5=light
            nbt_tag_header(&mut nbt, 9, "palette");
            nbt.push(10);
            nbt.extend_from_slice(&6i32.to_be_bytes());
            let entries: &[(&str, &[(&str, &str)])] = &[
                ("minecraft:air", &[]),
                ("minecraft:stone", &[]),
                ("minecraft:barrier", &[]),
                ("minecraft:oak_slab", &[("type", "bottom")]),
                ("minecraft:water", &[("level", "0")]),
                ("minecraft:light", &[("level", "15")]),
            ];
            for (name, props) in entries {
                nbt_tag_header(&mut nbt, 8, "Name");
                nbt_write_str(&mut nbt, name);
                if !props.is_empty() {
                    nbt_tag_header(&mut nbt, 10, "Properties");
                    for (k, v) in *props {
                        nbt_tag_header(&mut nbt, 8, k);
                        nbt_write_str(&mut nbt, v);
                    }
                    nbt.push(0);
                }
                nbt.push(0);
            }

            // 4096 blocks packed at 4 bits/entry -> 16 entries per i64 -> 256 longs.
            let mut blocks = [0u16; 4096];
            for z in 0..16 {
                for x in 0..16 {
                    blocks[(z << 4) | x] = 1; // stone floor at ly=0
                }
            }
            blocks[(1 << 8) | (4 << 4) | 4] = 2; // barrier
            blocks[(1 << 8) | (5 << 4) | 5] = 3; // oak_slab
            for z in 6..=7 {
                for x in 6..=7 {
                    blocks[(1 << 8) | (z << 4) | x] = 4; // 2x2 water pool
                }
            }
            blocks[(2 << 8) | (5 << 4) | 5] = 5; // invisible light=15

            nbt_tag_header(&mut nbt, 12, "data");
            nbt.extend_from_slice(&256i32.to_be_bytes());
            for chunk16 in blocks.as_chunks::<16>().0 {
                let mut word = 0u64;
                for (k, &v) in chunk16.iter().enumerate() {
                    word |= ((v as u64) & 0xf) << (k * 4);
                }
                nbt.extend_from_slice(&(word as i64).to_be_bytes());
            }
            nbt.push(0);
        }
        nbt.push(0);
    }
    nbt.push(0);
    let region_mca = make_single_chunk_mca(&nbt);

    // Entity chunk with one red_concrete block_display at (5.0, 65.5, 8.0).
    let mut ent_nbt = Vec::new();
    nbt_tag_header(&mut ent_nbt, 10, "");
    nbt_tag_header(&mut ent_nbt, 9, "Entities");
    ent_nbt.push(10);
    ent_nbt.extend_from_slice(&1i32.to_be_bytes());
    {
        nbt_tag_header(&mut ent_nbt, 8, "id");
        nbt_write_str(&mut ent_nbt, "minecraft:block_display");
        nbt_tag_header(&mut ent_nbt, 9, "Pos");
        ent_nbt.push(6); // double
        ent_nbt.extend_from_slice(&3i32.to_be_bytes());
        ent_nbt.extend_from_slice(&5.0f64.to_be_bytes());
        ent_nbt.extend_from_slice(&65.5f64.to_be_bytes());
        ent_nbt.extend_from_slice(&8.0f64.to_be_bytes());
        nbt_tag_header(&mut ent_nbt, 10, "block_state");
        nbt_tag_header(&mut ent_nbt, 8, "Name");
        nbt_write_str(&mut ent_nbt, "minecraft:red_concrete");
        ent_nbt.push(0);
        nbt_tag_header(&mut ent_nbt, 10, "brightness");
        nbt_tag_header(&mut ent_nbt, 3, "sky");
        ent_nbt.extend_from_slice(&15i32.to_be_bytes());
        nbt_tag_header(&mut ent_nbt, 3, "block");
        ent_nbt.extend_from_slice(&15i32.to_be_bytes());
        ent_nbt.push(0);
        ent_nbt.push(0);
    }
    ent_nbt.push(0);
    let ent_mca = make_single_chunk_mca(&ent_nbt);

    let file = std::fs::File::create(path).unwrap();
    let mut zw = ZipWriter::new(file);
    let opts = SimpleFileOptions::default();
    zw.start_file("world/region/r.0.0.mca", opts).unwrap();
    zw.write_all(&region_mca).unwrap();
    zw.start_file("world/entities/r.0.0.mca", opts).unwrap();
    zw.write_all(&ent_mca).unwrap();
    zw.finish().unwrap();
}

fn write_decorations(path: &std::path::Path, with_decor: bool) {
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_header(&mut nbt, 9, "Entities");
    nbt.push(10);
    nbt.extend_from_slice(&(if with_decor { 5i32 } else { 1i32 }).to_be_bytes());
    nbt_tag_string(&mut nbt, "id", "minecraft:pig");
    nbt_doubles(&mut nbt, "Pos", &[5.0, 3.0, 8.0]);
    nbt.push(0);
    if with_decor {
        for (kind, x) in [
            ("minecraft:item_frame", 4),
            ("minecraft:glow_item_frame", 6),
        ] {
            nbt_tag_string(&mut nbt, "id", kind);
            nbt_tag_byte(&mut nbt, "Facing", 3);
            for (name, value) in [("TileX", x), ("TileY", 2), ("TileZ", 8)] {
                nbt_tag_int(&mut nbt, name, value);
            }
            nbt_tag_header(&mut nbt, 10, "Item");
            nbt_tag_string(&mut nbt, "id", "minecraft:apple");
            nbt.extend_from_slice(&[0, 0]);
        }
        nbt_tag_string(&mut nbt, "id", "minecraft:painting");
        nbt_tag_byte(&mut nbt, "facing", 0);
        nbt_tag_string(&mut nbt, "variant", "minecraft:graham");
        for (name, value) in [("TileX", 8), ("TileY", 2), ("TileZ", 8)] {
            nbt_tag_int(&mut nbt, name, value);
        }
        nbt.push(0);
        nbt_tag_string(&mut nbt, "id", "minecraft:armor_stand");
        nbt_doubles(&mut nbt, "Pos", &[10.5, 1.0, 8.0]);
        nbt_tag_byte(&mut nbt, "ShowArms", 1);
        nbt_tag_header(&mut nbt, 10, "Pose");
        nbt_doubles(&mut nbt, "LeftArm", &[-45.0, 0.0, 0.0]);
        nbt.extend_from_slice(&[0, 0]);
    }
    nbt.push(0);
    std::fs::write(path, make_single_chunk_mca(&nbt)).unwrap();
}

#[test]
fn decorations_render_in_an_entity_only_world() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let dir = std::env::temp_dir().join(format!("mc_render_decor_{}", std::process::id()));
    let entities = dir.join("entities");
    std::fs::create_dir_all(&entities).unwrap();
    let path = entities.join("r.0.0.mca");
    let camera = Camera {
        x: 7.5,
        y: 2.5,
        z: 12.0,
        yaw: 180.0,
        pitch: 0.0,
        fov: 50.0,
        width: 320,
        height: 200,
        night_vision: false,
        view_distance: None,
    };
    write_decorations(&path, false);
    let blank = render_png(
        &load_world(&dir, Some(&assets)).unwrap(),
        Some(&assets),
        camera,
    )
    .unwrap();
    write_decorations(&path, true);
    let scene = load_world(&dir, Some(&assets)).unwrap();
    let png = render_png(&scene, Some(&assets), camera).unwrap();
    assert!(
        png != blank,
        "decorative entities must change the rendered frame"
    );
    let displays = &scene.chunks[&(0, 0)].displays;
    assert_eq!(displays.len(), 4);
    let parts = |index: usize| &displays[index].model.as_ref().unwrap().elements;
    for index in [0, 1] {
        let item = parts(index).last().unwrap();
        let face = &item.faces[mc_render::assets::FACE_SOUTH];
        assert_eq!(face.tex.as_ref().unwrap().pix[0].r, 220);
        assert_eq!(face.emissive, index == 1);
    }
    let painting = &displays[2];
    assert_eq!(painting.bounds.max_y - painting.bounds.min_y, 2.0);
    assert_eq!(
        parts(2)[0].faces[mc_render::assets::FACE_SOUTH]
            .tex
            .as_ref()
            .unwrap()
            .pix[0]
            .g,
        196
    );
    let sample = |camera: Camera| {
        let png = render_png(
            &scene,
            Some(&assets),
            Camera {
                width: 64,
                height: 64,
                ..camera
            },
        )
        .unwrap();
        let mut reader = png::Decoder::new(Cursor::new(png)).read_info().unwrap();
        let mut pixels = vec![0; reader.output_buffer_size()];
        reader.next_frame(&mut pixels).unwrap();
        let center = (32 * 64 + 32) * 3;
        [pixels[center], pixels[center + 1], pixels[center + 2]]
    };
    let painting_camera = Camera {
        x: 8.5,
        y: 3.0,
        ..camera
    };
    let [r, g, b] = sample(painting_camera);
    assert!(g > r + 60 && g > b + 60, "front must show the green canvas");
    let [r, g, _] = sample(Camera {
        z: 5.0,
        yaw: 0.0,
        ..painting_camera
    });
    assert!(r > g, "back must show the brown backing");
    let [r, g, b] = sample(Camera { x: 4.5, ..camera });
    assert!(
        r > g + 60 && r > b + 60,
        "frame must show the apple texture"
    );
    let stand = parts(3);
    assert_eq!(stand.len(), 10);
    assert!(
        stand[5].bounds.max_z > 0.4,
        "raised arm must project forwards"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn worker_reports_skipped_entities_and_missing_painting_textures() {
    let dir =
        std::env::temp_dir().join(format!("mc_render_entity_warnings_{}", std::process::id()));
    let entities = dir.join("entities");
    std::fs::create_dir_all(&entities).unwrap();
    write_decorations(&entities.join("r.0.0.mca"), true);
    let request = serde_json::json!({
        "id": "decorations",
        "packagePath": dir,
        "camera": {"x": 7.5, "y": 2.5, "z": 12, "yaw": 180, "pitch": 0, "width": 64, "height": 64},
    });
    let mut response = Vec::new();
    run_stdio_loop(Cursor::new(request.to_string()), &mut response, None).unwrap();
    let response: serde_json::Value = serde_json::from_slice(&response).unwrap();
    assert_eq!(response["ok"], true);
    assert_eq!(response["entityWarnings"]["skippedEntities"], 1);
    assert_eq!(response["entityWarnings"]["missingPaintingTextures"], 1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn renders_synthetic_world_with_assets_display_water_and_light() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let tmp = std::env::temp_dir().join(format!("mc_render_test_{}_{}.zip", std::process::id(), 1));
    build_synthetic_world_zip(&tmp);

    let scene = load_world(&tmp, Some(&assets)).unwrap();
    assert!(scene.has_data);
    assert!(scene.has_light);
    // Barrier must not be materialized; light=15 must propagate block light.
    assert_eq!(scene.block_id_at(4, 65, 4), 0);
    let (_, blk, ok) = scene.light_at(5, 66, 5);
    assert!(
        ok && blk == 15,
        "expected block light 15 at light block, got {blk}"
    );

    // Look directly at the red_concrete block_display at (5.5, 66.0, 8.5) from (5.5, 66.2, 3.0).
    let png_bytes = render_png(
        &scene,
        Some(&assets),
        Camera {
            x: 5.5,
            y: 66.2,
            z: 3.0,
            yaw: 0.0,
            pitch: 2.0,
            fov: 70.0,
            width: 160,
            height: 90,
            night_vision: false,
            view_distance: None,
        },
    )
    .unwrap();
    let dec = png::Decoder::new(Cursor::new(&png_bytes));
    let mut reader = dec.read_info().unwrap();
    let mut pixels = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((info.width, info.height), (160, 90));

    // Center pixel should hit the red_concrete block_display (R strongly > G and B).
    let cx = (info.width / 2) as usize;
    let cy = (info.height / 2) as usize;
    let off = (cy * info.width as usize + cx) * 3;
    let (r, g, b) = (pixels[off], pixels[off + 1], pixels[off + 2]);
    assert!(
        r > 120 && r > g + 60 && r > b + 60,
        "expected red block_display at center pixel, got rgb=({r},{g},{b})"
    );

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn file_backed_assets_render_the_same_frame_after_trim() {
    let pack = std::env::temp_dir().join(format!("mc_render_trim_{}.zip", std::process::id()));
    std::fs::write(&pack, build_test_assets_zip()).unwrap();
    let assets = AssetPack::open(&pack).unwrap();
    std::fs::remove_file(&pack).unwrap();
    let mut sec = TestSection::new(4, vec![("minecraft:air", &[]), ("minecraft:stone", &[])]);
    for (x, z) in [(8, 11), (5, 8), (11, 8)] {
        sec.set(x, 8, z, 1);
    }
    let path = write_region_zip("trim", &chunk_nbt(&[sec], None));
    let shot = serde_json::json!({"id":"s","packagePath":path,"camera":{"x":8.5,"y":72.5,"z":8.5,"panorama":true,"raster":true,"pitch":42}});
    let lines = run_worker(
        &[
            shot.clone(),
            serde_json::json!({"id":"t","trim":true}),
            shot,
        ],
        &assets,
    );
    std::fs::remove_file(path).unwrap();
    assert_eq!(lines[0]["renderer"], "raster");
    assert_eq!(
        (lines[1]["id"].as_str(), lines[1]["ok"].as_bool()),
        (Some("t"), Some(true))
    );
    assert_eq!(
        lines[0]["pngBase64"], lines[2]["pngBase64"],
        "trim must only drop caches"
    );
    let (_, _, rgb) = decode_rgb(
        &STANDARD
            .decode(lines[0]["pngBase64"].as_str().unwrap())
            .unwrap(),
    );
    let colors: std::collections::HashSet<&[u8]> = rgb.chunks(3).collect();
    assert!(
        colors.len() > 8,
        "textured frame expected from the file-backed pack"
    );
}

#[test]
fn raster_renders_4k_and_ray_refuses_it() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let mut sec = TestSection::new(4, vec![("minecraft:air", &[]), ("minecraft:stone", &[])]);
    for (x, z) in [(8, 11), (5, 8), (11, 8)] {
        sec.set(x, 8, z, 1);
    }
    let path = write_region_zip("uhd", &chunk_nbt(&[sec], None));
    let shot = |raster: bool| serde_json::json!({"id":"s","packagePath":path,"camera":{"x":8.5,"y":76.5,"z":2.5,"pitch":30,"width":3840,"height":2160,"raster":raster}});
    let lines = run_worker(&[shot(true), shot(false)], &assets);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(lines[0]["renderer"], "raster");
    let (w, h, rgb) = decode_rgb(
        &STANDARD
            .decode(lines[0]["pngBase64"].as_str().unwrap())
            .unwrap(),
    );
    assert_eq!((w, h), (3840, 2160));
    // Blocks and the half-resolution sky both reach the frame.
    let colors: std::collections::HashSet<&[u8]> = rgb.chunks(3).collect();
    assert!(colors.len() > 8);
    assert!(
        lines[1]["error"]
            .as_str()
            .unwrap()
            .contains("raster renderer")
    );
}

#[test]
fn coplanar_model_faces_draw_the_later_element() {
    // Two later halves cover the earlier cube's faces: the client draws them on top.
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    let files: &[(&str, Vec<u8>)] = &[
        (
            "assets/minecraft/blockstates/stone.json",
            br#"{"variants":{"":{"model":"minecraft:block/stone"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/stone.json",
            br##"{"textures":{"a":"minecraft:block/red","b":"minecraft:block/blue"},"elements":[
                {"from":[0,0,0],"to":[16,16,16],"faces":{"up":{"texture":"#a"},"north":{"texture":"#a"},"south":{"texture":"#a"},"west":{"texture":"#a"},"east":{"texture":"#a"}}},
                {"from":[0,0,0],"to":[7,16,16],"faces":{"up":{"texture":"#b"},"north":{"texture":"#b"},"south":{"texture":"#b"},"west":{"texture":"#b"}}},
                {"from":[7,0,0],"to":[16,16,16],"faces":{"up":{"texture":"#b"},"north":{"texture":"#b"},"south":{"texture":"#b"},"east":{"texture":"#b"}}}
            ]}"##
                .to_vec(),
        ),
        (
            "assets/minecraft/textures/block/red.png",
            make_solid_png(255, 0, 0, 255),
        ),
        (
            "assets/minecraft/textures/block/blue.png",
            make_solid_png(0, 0, 255, 255),
        ),
    ];
    for (name, data) in files {
        zip.start_file(*name, SimpleFileOptions::default()).unwrap();
        zip.write_all(data).unwrap();
    }
    let assets = AssetPack::from_bytes(zip.finish().unwrap().into_inner()).unwrap();
    let mut sec = TestSection::new(4, vec![("minecraft:air", &[]), ("minecraft:stone", &[])]);
    for x in 2..14 {
        for z in 2..14 {
            sec.set(x, 8, z, 1);
        }
    }
    let path = write_region_zip("coplanar", &chunk_nbt(&[sec], None));
    let lines = run_worker(
        &[
            serde_json::json!({"id":"s","packagePath":path,"camera":{"x":1.3,"y":76.7,"z":0.9,"yaw":-37,"pitch":38,"width":640,"height":480,"raster":true}}),
        ],
        &assets,
    );
    std::fs::remove_file(path).unwrap();
    assert_eq!(lines[0]["renderer"], "raster");
    let (_, _, rgb) = decode_rgb(
        &STANDARD
            .decode(lines[0]["pngBase64"].as_str().unwrap())
            .unwrap(),
    );
    let px = |r: bool| {
        rgb.chunks(3)
            .filter(|c| (c[0] > c[2]) == r && c[0].abs_diff(c[2]) > 30)
            .count()
    };
    assert!(px(false) > 10_000, "the blocks must fill the view");
    assert_eq!(px(true), 0, "the earlier element must not speckle through");
}

#[test]
fn minified_textures_sample_box_filtered_mips() {
    use mc_render::assets::TexImage;
    let texel = |v: u8, a: u8| mc_render::assets::Texel {
        r: v,
        g: v,
        b: v,
        a,
    };
    let tex = |pix: Vec<mc_render::assets::Texel>| TexImage {
        mips: Default::default(),
        w: 16,
        h: 16,
        pix,
        has_transparent: false,
        has_translucent: false,
    };
    let checker = tex((0..256)
        .map(|i| texel(if (i + i / 16) % 2 == 0 { 0 } else { 254 }, 255))
        .collect());
    assert_eq!(
        checker.sample_level(0.03, 0.5, TexImage::mip_level(1.5)).r,
        0,
        "magnified keeps texels"
    );
    assert_eq!(
        checker.sample_level(0.03, 0.5, TexImage::mip_level(4.)).r,
        127,
        "2 texels per pixel average 2x2"
    );
    assert_eq!(
        checker.sample_level(0.03, 0.5, TexImage::mip_level(1e6)).r,
        127,
        "past the last level stays on it"
    );
    // Transparent texels must not darken the colour of the opaque ones.
    let cutout = tex((0..256)
        .map(|i| {
            if i % 2 == 0 {
                texel(200, 255)
            } else {
                texel(0, 0)
            }
        })
        .collect());
    let t = cutout.sample_level(0.5, 0.5, TexImage::mip_level(4.));
    assert_eq!((t.r, t.a), (200, 128));
}

#[test]
fn stdio_worker_protocol_roundtrip_and_error_recovery() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let tmp =
        std::env::temp_dir().join(format!("mc_render_worker_{}_{}.zip", std::process::id(), 2));
    build_synthetic_world_zip(&tmp);

    let input = format!(
        "{}\n{}\n{}\n",
        serde_json::json!({
            "id": "shot-1",
            "packagePath": tmp.to_string_lossy(),
            "mapId": "test",
            "camera": {"x": 5.5, "y": 67.0, "z": 2.0, "yaw": 0.0, "pitch": 15.0, "fov": 75.0, "width": 128, "height": 72}
        }),
        serde_json::json!({
            "id": "shot-missing",
            "packagePath": "/nonexistent/package.zip",
            "mapId": "test",
            "camera": {"x": 0.0, "y": 70.0, "z": 0.0, "width": 128, "height": 72}
        }),
        serde_json::json!({
            "id": "shot-2",
            "packagePath": tmp.to_string_lossy(),
            "mapId": "test",
            "camera": {"x": 5.5, "y": 67.0, "z": 2.0, "yaw": 10.0, "pitch": 15.0, "fov": 75.0, "width": 128, "height": 72}
        }),
    );

    let mut out = Vec::new();
    run_stdio_loop(Cursor::new(input.as_bytes()), &mut out, Some(&assets)).unwrap();
    let lines: Vec<serde_json::Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);

    assert_eq!(lines[0]["id"], "shot-1");
    assert_eq!(lines[0]["ok"], true);
    let png1 = STANDARD
        .decode(lines[0]["pngBase64"].as_str().unwrap())
        .unwrap();
    assert!(png1.starts_with(b"\x89PNG\r\n\x1a\n"));

    // Error on shot-missing does not crash the worker; shot-2 still succeeds (via LRU cache).
    assert_eq!(lines[1]["id"], "shot-missing");
    assert_eq!(lines[1]["ok"], false);
    assert!(lines[1]["error"].as_str().is_some_and(|e| !e.is_empty()));

    assert_eq!(lines[2]["id"], "shot-2");
    assert_eq!(lines[2]["ok"], true);

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn night_vision_brightens_unlit_interior() {
    // Build a completely sealed stone room (x=2..12, y=64..70, z=2..12) with zero lights.
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_header(&mut nbt, 3, "xPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 3, "zPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&1i32.to_be_bytes());
    {
        nbt_tag_header(&mut nbt, 1, "Y");
        nbt.push(4);
        nbt_tag_header(&mut nbt, 10, "block_states");
        {
            nbt_tag_header(&mut nbt, 9, "palette");
            nbt.push(10);
            nbt.extend_from_slice(&2i32.to_be_bytes());
            for name in ["minecraft:air", "minecraft:stone"] {
                nbt_tag_header(&mut nbt, 8, "Name");
                nbt_write_str(&mut nbt, name);
                nbt.push(0);
            }
            let mut blocks = [0u16; 4096];
            for ly in 0..=6 {
                for z in 2..=12 {
                    for x in 2..=12 {
                        let boundary = ly == 0 || ly == 6 || x == 2 || x == 12 || z == 2 || z == 12;
                        if boundary {
                            blocks[(ly << 8) | (z << 4) | x] = 1;
                        }
                    }
                }
            }
            nbt_tag_header(&mut nbt, 12, "data");
            nbt.extend_from_slice(&256i32.to_be_bytes());
            for chunk16 in blocks.as_chunks::<16>().0 {
                let mut word = 0u64;
                for (k, &v) in chunk16.iter().enumerate() {
                    word |= ((v as u64) & 0xf) << (k * 4);
                }
                nbt.extend_from_slice(&(word as i64).to_be_bytes());
            }
            nbt.push(0);
        }
        nbt.push(0);
    }
    nbt.push(0);
    let region_mca = make_single_chunk_mca(&nbt);

    let tmp = std::env::temp_dir().join(format!("mc_render_nv_{}_{}.zip", std::process::id(), 3));
    let mut zw = ZipWriter::new(std::fs::File::create(&tmp).unwrap());
    zw.start_file("region/r.0.0.mca", SimpleFileOptions::default())
        .unwrap();
    zw.write_all(&region_mca).unwrap();
    zw.finish().unwrap();

    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let input = format!(
        "{}\n{}\n",
        serde_json::json!({
            "id": "dark",
            "packagePath": tmp.to_string_lossy(),
            "camera": {"x": 7.0, "y": 66.5, "z": 5.0, "yaw": 0.0, "pitch": 0.0, "width": 96, "height": 64, "nightVision": false}
        }),
        serde_json::json!({
            "id": "lit",
            "packagePath": tmp.to_string_lossy(),
            "camera": {"x": 7.0, "y": 66.5, "z": 5.0, "yaw": 0.0, "pitch": 0.0, "width": 96, "height": 64, "nightVision": true}
        }),
    );
    let mut out = Vec::new();
    run_stdio_loop(Cursor::new(input.as_bytes()), &mut out, Some(&assets)).unwrap();
    let lines: Vec<serde_json::Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);

    let mean_luma = |b64: &str| -> f64 {
        let png_bytes = STANDARD.decode(b64).unwrap();
        let dec = png::Decoder::new(Cursor::new(&png_bytes));
        let mut reader = dec.read_info().unwrap();
        let mut pixels = vec![0u8; reader.output_buffer_size()];
        reader.next_frame(&mut pixels).unwrap();
        let sum: f64 = pixels.iter().map(|&b| f64::from(b)).sum();
        sum / pixels.len() as f64
    };
    let dark_luma = mean_luma(lines[0]["pngBase64"].as_str().unwrap());
    let lit_luma = mean_luma(lines[1]["pngBase64"].as_str().unwrap());
    assert!(
        dark_luma < 35.0 && lit_luma > dark_luma * 3.0,
        "expected nightVision to brighten dark room: dark={dark_luma:.1} lit={lit_luma:.1}"
    );

    let _ = std::fs::remove_file(&tmp);
}

fn integrity_chunk(version: i32, sections: &[(&[&str], Option<i64>)]) -> Vec<u8> {
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_int(&mut nbt, "DataVersion", version);
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&(sections.len() as i32).to_be_bytes());
    for (y, (palette, first_word)) in sections.iter().enumerate() {
        nbt_tag_byte(&mut nbt, "Y", y as i8);
        nbt_tag_header(&mut nbt, 10, "block_states");
        nbt_tag_header(&mut nbt, 9, "palette");
        nbt.push(10);
        nbt.extend_from_slice(&(palette.len() as i32).to_be_bytes());
        for name in *palette {
            nbt_tag_string(&mut nbt, "Name", name);
            nbt.push(0);
        }
        if let Some(word) = first_word {
            nbt_tag_header(&mut nbt, 12, "data");
            nbt.extend_from_slice(&256i32.to_be_bytes());
            nbt.extend_from_slice(&word.to_be_bytes());
            nbt.extend_from_slice(&[0; 255 * 8]);
        }
        nbt.extend_from_slice(&[0, 0]);
    }
    nbt.push(0);
    make_single_chunk_mca(&nbt)
}

#[test]
fn external_chunk_loads_from_directory_and_zip_and_missing_payload_errors() {
    let dir = std::env::temp_dir().join(format!("mc_render_mcc_{}", std::process::id()));
    let regions = dir.join("world/region");
    std::fs::create_dir_all(&regions).unwrap();
    let mut mca = integrity_chunk(3955, &[(&["minecraft:stone"], None)]);
    let length = u32::from_be_bytes(mca[8192..8196].try_into().unwrap()) as usize;
    let payload = mca[8197..8196 + length].to_vec();
    mca[8192..8197].copy_from_slice(&[0, 0, 0, 1, 0x82]);
    mca[8197..].fill(0);
    // Last slot of r.-1.-1 houses chunk (-1, -1).
    mca[..4].fill(0);
    mca[4092..4096].copy_from_slice(&[0, 0, 2, 1]);
    let region = regions.join("r.-1.-1.mca");
    let sidecar = regions.join("c.-1.-1.mcc");
    std::fs::write(&region, &mca).unwrap();
    std::fs::write(&sidecar, &payload).unwrap();
    let zip = dir.join("package.zip");
    let mut writer = ZipWriter::new(std::fs::File::create(&zip).unwrap());
    for (name, bytes) in [
        ("world/region/r.-1.-1.mca", &mca),
        ("world/region/c.-1.-1.mcc", &payload),
    ] {
        writer
            .start_file(name, SimpleFileOptions::default())
            .unwrap();
        writer.write_all(bytes).unwrap();
    }
    writer.finish().unwrap();
    for path in [&dir, &zip] {
        let scene = load_world(path, None).unwrap();
        assert_ne!(scene.block_id_at(-1, 0, -1), 0, "external terrain missing");
    }

    std::fs::remove_file(sidecar).unwrap();
    match load_world(&dir, None) {
        Err(err) => assert!(err.contains("c.-1.-1.mcc") && err.contains("chunk (-1, -1)")),
        Ok(_) => panic!("missing sidecar returned a scene"),
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn worker_reports_unknown_version_and_invalid_packed_palette() {
    let dir = std::env::temp_dir().join(format!("mc_render_integrity_{}", std::process::id()));
    let regions = dir.join("region");
    std::fs::create_dir_all(&regions).unwrap();
    let region = regions.join("r.0.0.mca");
    let request = serde_json::json!({
        "id": "integrity",
        "packagePath": dir,
        "camera": {"x": 8, "y": 30, "z": 8, "yaw": 0, "pitch": 70, "width": 64, "height": 64},
    });
    let render = |data: &[u8]| {
        std::fs::write(&region, data).unwrap();
        let mut response = Vec::new();
        run_stdio_loop(Cursor::new(request.to_string()), &mut response, None).unwrap();
        serde_json::from_slice::<serde_json::Value>(&response).unwrap()
    };
    let corrupt = (&["minecraft:air", "minecraft:stone"][..], Some(15));
    let response = render(&integrity_chunk(
        9999,
        &[(&["minecraft:stone"], None), corrupt],
    ));
    assert_eq!(response["ok"], true);
    assert!(response["pngBase64"].is_string());
    let warnings = response["warnings"]
        .as_array()
        .expect("missing diagnostics");
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().unwrap().contains("unknown DataVersion 9999"))
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().unwrap().contains("section Y=1: corrupt palette"))
    );

    let response = render(&integrity_chunk(3955, &[corrupt]));
    assert_eq!(response["ok"], false);
    assert!(
        response["error"]
            .as_str()
            .unwrap()
            .contains("corrupt palette")
    );
    assert!(response.get("pngBase64").is_none());
    std::fs::remove_dir_all(dir).unwrap();
}

fn nbt_tag_int(out: &mut Vec<u8>, name: &str, v: i32) {
    nbt_tag_header(out, 3, name);
    out.extend_from_slice(&v.to_be_bytes());
}

fn nbt_tag_float(out: &mut Vec<u8>, name: &str, v: f32) {
    nbt_tag_header(out, 5, name);
    out.extend_from_slice(&v.to_be_bytes());
}

fn nbt_tag_byte(out: &mut Vec<u8>, name: &str, v: i8) {
    nbt_tag_header(out, 1, name);
    out.push(v as u8);
}

fn nbt_tag_string(out: &mut Vec<u8>, name: &str, s: &str) {
    nbt_tag_header(out, 8, name);
    nbt_write_str(out, s);
}

fn nbt_doubles(out: &mut Vec<u8>, name: &str, vals: &[f64]) {
    nbt_tag_header(out, 9, name);
    out.push(6);
    out.extend_from_slice(&(vals.len() as i32).to_be_bytes());
    for v in vals {
        out.extend_from_slice(&v.to_be_bytes());
    }
}

fn make_font_png() -> Vec<u8> {
    // 128x8: cell 0 all white (glyph 'A'), cell 1 left-half white (glyph 'B'),
    // rest transparent.
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, 128, 8);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().unwrap();
    let mut data = vec![0u8; 128 * 8 * 4];
    for y in 0..8 {
        for x in 0..8 {
            let o = (y * 128 + x) * 4;
            data[o..o + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
        for x in 8..12 {
            let o = (y * 128 + x) * 4;
            data[o..o + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    w.write_image_data(&data).unwrap();
    drop(w);
    out
}

fn build_display_assets_zip() -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    let opts = SimpleFileOptions::default();
    let mut unifont = ZipWriter::new(Cursor::new(Vec::new()));
    unifont.start_file("test.hex", opts).unwrap();
    unifont
        .write_all(b"1F680:18183C3C7E5A5A7E7E3C3C2424420000")
        .unwrap();
    let unifont = unifont.finish().unwrap().into_inner();

    let files: &[(&str, Vec<u8>)] = &[
        ("assets/minecraft/font/fallback.zip", unifont),
        (
            "assets/minecraft/lang/en_us.json",
            br#"{"test.status":"%2$s %1$s %%"}"#.to_vec(),
        ),
        (
            "assets/minecraft/blockstates/stone.json",
            br#"{"variants":{"":{"model":"minecraft:block/stone"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/cube_all.json",
            br##"{"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
                "down":{"texture":"#all"},"up":{"texture":"#all"},
                "north":{"texture":"#all"},"south":{"texture":"#all"},
                "west":{"texture":"#all"},"east":{"texture":"#all"}}}]}"##
                .to_vec(),
        ),
        (
            "assets/minecraft/models/block/stone.json",
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/stone"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/stone.json",
            br#"{"parent":"minecraft:block/stone"}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/item/apple.json",
            br#"{"parent":"minecraft:item/generated","textures":{"layer0":"minecraft:item/apple"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/generated.json",
            br#"{"parent":"builtin/generated","display":{"fixed":{"rotation":[0,180,0],"scale":[1,1,1]}}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/textures/block/stone.png",
            make_solid_png(128, 128, 128, 255),
        ),
        (
            "assets/minecraft/textures/block/oak_planks.png",
            make_solid_png(160, 120, 80, 255),
        ),
        (
            "assets/minecraft/textures/item/apple.png",
            make_solid_png(220, 30, 30, 255),
        ),
        (
            "assets/minecraft/font/default.json",
            br#"{"providers":[{"type":"reference","id":"minecraft:include/test"},{"type":"reference","id":"minecraft:include/late"}]}"#.to_vec(),
        ),
        (
            "assets/minecraft/font/include/test.json",
            br#"{"providers":[
                {"type":"space","advances":{" ":4}},
                {"type":"bitmap","file":"minecraft:font/test.png","ascent":7,
                 "chars":["AB              "] }
            ]}"#
            .to_vec(),
        ),
        // Per-component font: same texture, swapped cells ('A' reads the
        // half-inked cell, 'B' the full one), so a font switch changes pixels.
        (
            "assets/minecraft/font/alt.json",
            br#"{"providers":[
                {"type":"bitmap","file":"minecraft:font/test.png","ascent":7,
                 "chars":["BA              "] }
            ]}"#
            .to_vec(),
        ),
        (
            "assets/minecraft/textures/painting/graham.png",
            make_solid_png(32, 196, 60, 255),
        ),
        ("assets/minecraft/textures/font/test.png", make_font_png()),
        // Later reference must NOT shadow the earlier bitmap glyph ('A' would
        // get unihex advance 8.0 instead of bitmap 9.0 if load order inverted).
        (
            "assets/minecraft/font/include/late.json",
            br#"{"providers":[{"type":"unihex","hex_file":"minecraft:late.hex"},{"type":"unihex","hex_file":"minecraft:font/fallback.zip"}]}"#.to_vec(),
        ),
        (
            "assets/minecraft/font/late.hex",
            br#"41:FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF"#.to_vec(),
        ),
    ];
    for (name, data) in files {
        zw.start_file(*name, opts).unwrap();
        zw.write_all(data).unwrap();
    }
    zw.finish().unwrap();
    buf.into_inner()
}

fn build_display_world_zip(path: &PathBuf, with_text: bool) {
    // Flat stone floor at y=64 (section Y=4, ly=0) + three displays at y~66.
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_header(&mut nbt, 3, "xPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 3, "zPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&1i32.to_be_bytes());
    {
        nbt_tag_header(&mut nbt, 1, "Y");
        nbt.push(4);
        nbt_tag_header(&mut nbt, 10, "block_states");
        {
            nbt_tag_header(&mut nbt, 9, "palette");
            nbt.push(10);
            nbt.extend_from_slice(&2i32.to_be_bytes());
            for name in ["minecraft:air", "minecraft:stone"] {
                nbt_tag_header(&mut nbt, 8, "Name");
                nbt_write_str(&mut nbt, name);
                nbt.push(0);
            }
            let mut blocks = [0u16; 4096];
            for z in 0..16 {
                for x in 0..16 {
                    blocks[(z << 4) | x] = 1;
                }
            }
            nbt_tag_header(&mut nbt, 12, "data");
            nbt.extend_from_slice(&256i32.to_be_bytes());
            for chunk16 in blocks.as_chunks::<16>().0 {
                let mut word = 0u64;
                for (k, &v) in chunk16.iter().enumerate() {
                    word |= ((v as u64) & 0xf) << (k * 4);
                }
                nbt.extend_from_slice(&(word as i64).to_be_bytes());
            }
            nbt.push(0);
        }
        nbt.push(0);
    }
    nbt.push(0);
    let region_mca = make_single_chunk_mca(&nbt);

    let mut ent = Vec::new();
    nbt_tag_header(&mut ent, 10, "");
    nbt_tag_header(&mut ent, 9, "Entities");
    ent.push(10);
    ent.extend_from_slice(&2i32.to_be_bytes());
    {
        // item_display: stone, mode none, at (5.0, 66.0, 8.0).
        nbt_tag_string(&mut ent, "id", "minecraft:item_display");
        nbt_doubles(&mut ent, "Pos", &[5.0, 66.0, 8.0]);
        nbt_tag_header(&mut ent, 10, "item");
        nbt_tag_string(&mut ent, "id", "minecraft:stone");
        ent.push(0);
        nbt_tag_string(&mut ent, "item_display", "none");
        ent.push(0);
    }
    {
        // text_display "A" with opaque red background at (7.0, 66.0, 8.0).
        nbt_tag_string(&mut ent, "id", "minecraft:text_display");
        nbt_doubles(&mut ent, "Pos", &[7.0, 66.0, 8.0]);
        if with_text {
            nbt_tag_string(&mut ent, "text", r#"{"text":"A"}"#);
        } else {
            nbt_tag_string(&mut ent, "text", r#"{"text":""}"#);
        }
        nbt_tag_string(&mut ent, "alignment", "center");
        nbt_tag_int(&mut ent, "background", 0xFF20_1010u32 as i32);
        nbt_tag_byte(&mut ent, "shadow", 0);
        ent.push(0);
    }
    ent.push(0);
    let ent_mca = make_single_chunk_mca(&ent);

    let file = std::fs::File::create(path).unwrap();
    let mut zw = ZipWriter::new(file);
    let opts = SimpleFileOptions::default();
    zw.start_file("world/region/r.0.0.mca", opts).unwrap();
    zw.write_all(&region_mca).unwrap();
    zw.start_file("world/entities/r.0.0.mca", opts).unwrap();
    zw.write_all(&ent_mca).unwrap();
    zw.finish().unwrap();
}

#[test]
fn item_display_resolves_models_and_centers_geometry() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    // Block-item: stone resolves through minecraft:block/stone with no display map.
    let stone = assets.resolve_item("minecraft:stone").unwrap();
    assert!(!stone.model.elements.is_empty());
    assert!(stone.display.is_empty());
    assert_eq!(
        stone.display_matrix("none").0,
        mc_render::assets::euler_xyz(0.0, 0.0, 0.0).0
    );
    // Generated item: apple extrudes the layer sprite; fixed mode is RotY(180).
    let apple = assets.resolve_item("minecraft:apple").unwrap();
    assert!(!apple.model.elements.is_empty());
    let fixed = apple.display_matrix("fixed");
    let (x, _, z) = mc_render::math::Affine3x4(fixed.0).apply_point(1.0, 0.0, 0.0);
    assert!(
        (x + 1.0).abs() < 1e-9 && z.abs() < 1e-9,
        "fixed must flip X: ({x},{z})"
    );
    // Mode none is identity even when the map has other modes.
    let (nx, _, nz) = apple.display_matrix("none").apply_point(1.0, 0.0, 0.0);
    assert!((nx - 1.0).abs() < 1e-9 && nz.abs() < 1e-9);
}

#[test]
fn font_reference_chain_loads_bitmap_and_space() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let font = assets.font().unwrap();
    assert!(font.glyphs.contains_key(&'A'));
    assert_eq!(font.spaces.get(&' '), Some(&4.0));
    assert_eq!(font.glyphs.get(&'A').unwrap().advance, 9.0);
}

#[test]
fn text_bake_measures_wrap_and_alignment() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let font = assets.font().unwrap();
    let one = bake(&font, r#"{"text":"A"}"#, 200.0, "center", 255, false);
    assert_eq!(one.width_px, 9.0);
    // Client-measured: a one-line block is 10px (background 11px with its pad).
    assert_eq!(one.height_px, mc_render::text::LINE_ADVANCE_PX);
    assert!(one.tex.pix.iter().any(|t| t.a > 12));
    // "A A" at line_width 10 wraps: space does not fit, second A moves down.
    let two = bake(&font, r#"{"text":"A A"}"#, 10.0, "left", 255, false);
    assert_eq!(two.height_px, 2.0 * mc_render::text::LINE_ADVANCE_PX);
    // Bare JSON list of components (vanilla allows it): bold middle adds 1px.
    let arr = bake(
        &font,
        r#"["A",{"text":"A","bold":true},"A"]"#,
        200.0,
        "left",
        255,
        false,
    );
    assert_eq!(arr.width_px, 28.0);
    // A bold space is one pixel wider, as in the client (4 + 1).
    let spaced = bake(
        &font,
        r#"{"text":" ","bold":true}"#,
        200.0,
        "left",
        255,
        false,
    );
    assert_eq!(spaced.width_px, 5.0);
    // The space a line wraps at is dropped: "A A" wraps to two 9px lines.
    assert_eq!(two.width_px, 9.0);
    assert!(arr.tex.pix.iter().any(|t| t.a > 12));
}

#[test]
fn displays_ingest_and_text_changes_the_shot() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let with = std::env::temp_dir().join(format!("mc_render_disp_on_{}.zip", std::process::id()));
    let without =
        std::env::temp_dir().join(format!("mc_render_disp_off_{}.zip", std::process::id()));
    build_display_world_zip(&with, true);
    build_display_world_zip(&without, false);

    let scene = load_world(&with, Some(&assets)).unwrap();
    let chunk = scene.chunks.get(&(0, 0)).unwrap();
    assert!(chunk.displays.len() >= 2, "item + text displays ingested");

    // Item geometry is centred at the entity position (unlike block corners).
    let item = chunk
        .displays
        .iter()
        .find(|d| (d.anchor[0] - 5.0).abs() < 1e-9)
        .expect("item display present");
    let cx = (item.bounds.min_x + item.bounds.max_x) / 2.0;
    let cy = (item.bounds.min_y + item.bounds.max_y) / 2.0;
    let cz = (item.bounds.min_z + item.bounds.max_z) / 2.0;
    for (c, p) in [(cx, 5.0), (cy, 66.0), (cz, 8.0)] {
        assert!(
            (c - p).abs() < 1e-6,
            "item centred at Pos: got ({cx},{cy},{cz})"
        );
    }

    // Text front faces +Z (south): view it from the south side.
    let cam = Camera {
        x: 6.0,
        y: 66.1,
        z: 13.0,
        yaw: 180.0,
        pitch: 0.0,
        fov: 70.0,
        width: 160,
        height: 90,
        night_vision: false,
        view_distance: None,
    };
    let a = render_png(
        &load_world(&with, Some(&assets)).unwrap(),
        Some(&assets),
        cam,
    )
    .unwrap();
    let b = render_png(
        &load_world(&without, Some(&assets)).unwrap(),
        Some(&assets),
        cam,
    )
    .unwrap();
    assert_ne!(a, b, "text display must change the rendered shot");

    // Backside view (from the north) must stay blank: vanilla culls text backs.
    let back = Camera {
        yaw: 0.0,
        z: 3.0,
        ..cam
    };
    let c = render_png(
        &load_world(&with, Some(&assets)).unwrap(),
        Some(&assets),
        back,
    )
    .unwrap();
    let d = render_png(
        &load_world(&without, Some(&assets)).unwrap(),
        Some(&assets),
        back,
    )
    .unwrap();
    assert_eq!(c, d, "text backside must stay invisible like vanilla");

    let _ = std::fs::remove_file(&with);
    let _ = std::fs::remove_file(&without);
}

fn write_display_entities(path: &std::path::Path, count: i32, write: impl FnOnce(&mut Vec<u8>)) {
    let entities = path.join("entities");
    std::fs::create_dir_all(&entities).unwrap();
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_header(&mut nbt, 9, "Entities");
    nbt.push(10);
    nbt.extend_from_slice(&count.to_be_bytes());
    write(&mut nbt);
    nbt.push(0);
    std::fs::write(entities.join("r.0.0.mca"), make_single_chunk_mca(&nbt)).unwrap();
}

#[test]
fn see_through_text_blends_nearest_layers_by_depth() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let path =
        std::env::temp_dir().join(format!("mc_render_overlay_layers_{}", std::process::id()));
    let camera = cam(8.0, 6.2, 13.0, 180.0, 0.0, 45.0, 64);
    let render = |layers: &[(f64, u32)]| {
        write_display_entities(&path, layers.len() as i32, |nbt| {
            for &(z, background) in layers {
                nbt_tag_string(nbt, "id", "minecraft:text_display");
                nbt_doubles(nbt, "Pos", &[8.0, 6.0, z]);
                nbt_tag_byte(nbt, "see_through", 1);
                nbt_tag_string(nbt, "text", r#"{"text":"A"}"#);
                // Discard-range opacity (vanilla drops 4..=26): background-only
                // layers, so the blend test sees no text ink.
                nbt_tag_byte(nbt, "text_opacity", 8);
                nbt_tag_int(nbt, "background", background as i32);
                nbt.push(0);
            }
        });
        let request = serde_json::json!({"id":"layers", "packagePath": path, "camera": camera});
        let mut output = Vec::new();
        run_stdio_loop(
            Cursor::new(format!("{request}\n")),
            &mut output,
            Some(&assets),
        )
        .unwrap();
        let response: serde_json::Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(response["ok"], true, "{response}");
        let png = STANDARD
            .decode(response["pngBase64"].as_str().unwrap())
            .unwrap();
        (
            png,
            response["entityWarnings"]["overlayLayersDropped"]
                .as_u64()
                .unwrap_or(0),
        )
    };
    let front = (8.0, 0x80ff0000);
    let back = (7.0, 0x8000ff00);
    let (pair, dropped) = render(&[front, back]);
    assert_eq!(dropped, 0);
    assert_eq!(
        pair,
        render(&[back, front]).0,
        "NBT order must not affect depth order"
    );
    let [r, g, _] = center_pixel(&pair);
    assert!(r > g, "nearer red must blend over green");
    assert!(
        g > center_pixel(&render(&[front]).0)[1],
        "farther green must contribute"
    );
    assert!(
        r > center_pixel(&render(&[back]).0)[0],
        "nearer red must contribute"
    );

    let nearest = [
        front,
        back,
        (6.0, 0x20000000),
        (5.0, 0x20000000),
        (4.0, 0x20000000),
        (3.0, 0x20000000),
        (2.0, 0x20000000),
        (1.0, 0x20000000),
    ];
    let (eight, dropped) = render(&nearest);
    assert_eq!(dropped, 0);
    let mut crowded = vec![(0.5, 0xff0000ff)];
    crowded.extend(nearest);
    let (nine, dropped) = render(&crowded);
    assert!(dropped > 0, "overflow must be reported by the worker");
    assert_eq!(
        center_pixel(&eight),
        center_pixel(&nine),
        "the farthest layer must be dropped"
    );
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn display_bounds_include_empty_sections_and_chunk_limits_reject_whole_entities() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let path =
        std::env::temp_dir().join(format!("mc_render_display_bounds_{}", std::process::id()));
    let block = |nbt: &mut Vec<u8>, pos: [f64; 3], scale: [f64; 3]| {
        nbt_tag_string(nbt, "id", "minecraft:block_display");
        nbt_doubles(nbt, "Pos", &pos);
        nbt_tag_header(nbt, 10, "block_state");
        nbt_tag_string(nbt, "Name", "minecraft:red_concrete");
        nbt.push(0);
        nbt_tag_header(nbt, 10, "transformation");
        nbt_doubles(nbt, "scale", &scale);
        nbt.extend_from_slice(&[0, 0]);
    };
    write_display_entities(&path, 2, |nbt| {
        block(nbt, [15.0, 31.5, 8.0], [2.0, 1.5, 1.0]);
        block(nbt, [18.0, 32.0, 8.0], [0.00001, 1.0, 1.0]);
    });
    let scene = load_world(&path, Some(&assets)).unwrap();
    assert!(scene.has_data && scene.max_y >= 32 && scene.max_x >= 16);
    assert_eq!(scene.chunks[&(0, 0)].displays.len(), 1);
    assert_eq!(scene.chunks[&(1, 0)].displays.len(), 1);
    assert_eq!(scene.entity_warnings.degenerate_displays, 1);
    let camera = Camera {
        x: 16.0,
        y: 32.25,
        z: 13.0,
        yaw: 180.0,
        pitch: 0.0,
        fov: 50.0,
        width: 160,
        height: 100,
        night_vision: false,
        view_distance: None,
    };
    let png = render_png(&scene, Some(&assets), camera).unwrap();
    let mut image = png::Decoder::new(Cursor::new(png)).read_info().unwrap();
    let mut pixels = vec![0; image.output_buffer_size()];
    let info = image.next_frame(&mut pixels).unwrap();
    for x in [65, 95] {
        let offset = 50 * info.line_size + x * 3;
        assert!(
            pixels[offset] > 2 * pixels[offset + 1],
            "display is red on both sides of x=16"
        );
    }

    write_display_entities(&path, 513, |nbt| {
        for _ in 0..512 {
            block(nbt, [1.0, 31.0, 8.0], [1.0; 3]);
        }
        block(nbt, [15.0, 31.5, 8.0], [2.0, 1.5, 1.0]);
    });
    let scene = load_world(&path, Some(&assets)).unwrap();
    assert!(
        !scene.chunks.contains_key(&(1, 0)),
        "full neighbor rejects the entire display"
    );
    let request = serde_json::json!({"id":"cap", "packagePath": path, "camera": camera});
    let mut output = Vec::new();
    run_stdio_loop(
        Cursor::new(format!("{request}\n")),
        &mut output,
        Some(&assets),
    )
    .unwrap();
    let resp: serde_json::Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["entityWarnings"]["displayLimitExceeded"], 1);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn display_item_components_and_text_appearance_survive_nbt_loading() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let path = std::env::temp_dir().join(format!(
        "mc_render_display_appearance_{}",
        std::process::id()
    ));
    let fixture = |dye| {
        write_display_entities(&path, 2, |nbt| {
            nbt_tag_string(nbt, "id", "minecraft:item_display");
            nbt_doubles(nbt, "Pos", &[6.0, 6.0, 8.0]);
            nbt_tag_header(nbt, 10, "item");
            nbt_tag_string(nbt, "id", "minecraft:stone");
            nbt_tag_header(nbt, 10, "components");
            nbt_tag_string(nbt, "minecraft:item_model", "minecraft:apple");
            nbt_tag_int(nbt, "minecraft:custom_model_data", 8);
            if dye {
                nbt_tag_int(nbt, "minecraft:dyed_color", 0x0000ff);
            }
            nbt.extend_from_slice(&[0, 0, 0]);

            nbt_tag_string(nbt, "id", "minecraft:text_display");
            nbt_doubles(nbt, "Pos", &[8.0, 6.0, 8.0]);
            nbt_tag_string(nbt, "billboard", "center");
            nbt_tag_byte(nbt, "see_through", 1);
            nbt_tag_byte(nbt, "text_opacity", 84);
            nbt_tag_int(nbt, "line_width", 15);
            nbt_tag_int(nbt, "background", 0x080000ff);
            let prefix = br#"{"translate":"test.status","with":["A",""#;
            let suffix = br#""]}"#;
            nbt_tag_header(nbt, 8, "text");
            nbt.extend_from_slice(&((prefix.len() + 6 + suffix.len()) as u16).to_be_bytes());
            nbt.extend_from_slice(prefix);
            nbt.extend_from_slice(&[0xed, 0xa0, 0xbd, 0xed, 0xba, 0x80]); // U+1F680 in Java NBT
            nbt.extend_from_slice(suffix);
            nbt.push(0);
        });
        load_world(&path, Some(&assets)).unwrap()
    };
    let scene = fixture(true);
    let text = &scene.overlays[0];
    assert_eq!(text.billboard, 3);
    let model = text.model.as_ref().unwrap();
    let tex = model.elements[0].faces[mc_render::assets::FACE_SOUTH]
        .tex
        .as_ref()
        .unwrap();
    assert_eq!(tex.pix[0].a, 8);
    assert!(tex.pix.iter().any(|p| p.a > 84 && p.a < 96));
    assert!(
        model.elements[0].bounds.max_y > 0.5,
        "the translated arguments wrap at line_width"
    );
    assert_eq!(
        serde_json::to_value(scene.entity_warnings).unwrap()["ignoredCustomModelData"],
        1
    );
    let camera = Camera {
        x: 7.0,
        y: 6.2,
        z: 13.0,
        yaw: 180.0,
        pitch: 0.0,
        fov: 50.0,
        width: 160,
        height: 100,
        night_vision: false,
        view_distance: None,
    };
    assert_ne!(
        render_png(&scene, Some(&assets), camera).unwrap(),
        render_png(&fixture(false), Some(&assets), camera).unwrap(),
    );
    let font = assets.font().unwrap();
    assert!(font.has_glyph('🚀'), "nested unihex ZIP supplies the glyph");
    // Unihex rows decode on first use, not at font load.
    assert!(!font.glyphs.contains_key(&'🚀'));
    assert_eq!(font.glyph('🚀').unwrap().tex.h, 16);
    let direct = bake(&font, r#"["🚀"," A %"]"#, 15.0, "center", 84, false);
    let translated = bake(
        &font,
        r#"{"translate":"test.status","with":["A","🚀"]}"#,
        15.0,
        "center",
        84,
        false,
    );
    assert_eq!(direct.width_px, translated.width_px);
    assert_eq!(direct.height_px, translated.height_px);
    assert_eq!(
        direct.tex.pix.iter().map(|p| p.a).collect::<Vec<_>>(),
        translated.tex.pix.iter().map(|p| p.a).collect::<Vec<_>>()
    );
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn glyph_bake_covers_exactly_its_cell() {
    // An 8x8 inked cell is 8x8 font pixels: no stroke spills into neighbours
    // (the client draws one nearest-sampled quad per glyph).
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let font = assets.font().unwrap();
    let baked = bake(&font, r#"{"text":"A"}"#, 200.0, "left", 255, false);
    let k = mc_render::text::OVERSAMPLE;
    let inked: Vec<(usize, usize)> = (0..baked.tex.h)
        .flat_map(|y| (0..baked.tex.w).map(move |x| (x, y)))
        .filter(|&(x, y)| baked.tex.pix[y * baked.tex.w + x].a > 12)
        .collect();
    assert_eq!(inked.len(), 64 * k * k);
    assert!(inked.iter().all(|&(x, y)| x < 8 * k && y < 8 * k));
}

#[test]
fn textures_sample_nearest_texel() {
    // Block, item and font atlases are nearest-filtered in the client.
    let black = mc_render::assets::Texel {
        r: 0,
        g: 0,
        b: 0,
        a: 255,
    };
    let white = mc_render::assets::Texel {
        r: 255,
        g: 255,
        b: 255,
        a: 255,
    };
    let tex = mc_render::assets::TexImage {
        mips: Default::default(),
        w: 2,
        h: 1,
        pix: vec![black, white],
        has_transparent: false,
        has_translucent: false,
    };
    assert_eq!(tex.sample(0.45, 0.5).r, 0);
    assert_eq!(tex.sample(0.55, 0.5).r, 255);
}

#[test]
fn block_entity_atlases_replace_fallbacks_and_banner_patterns_change_pixels() {
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    for (name, rgb) in [
        ("chest/normal", [170, 100, 20]),
        ("bed/blue", [40, 80, 220]),
        ("banner_base", [240; 3]),
        ("banner/base", [255; 3]),
        ("banner/stripe_center", [255; 3]),
    ] {
        zip.start_file(
            format!("assets/minecraft/textures/entity/{name}.png"),
            SimpleFileOptions::default(),
        )
        .unwrap();
        zip.write_all(&make_solid_png(rgb[0], rgb[1], rgb[2], 255))
            .unwrap();
    }
    let assets = AssetPack::from_bytes(zip.finish().unwrap().into_inner()).unwrap();
    let path =
        std::env::temp_dir().join(format!("mc_render_block_entities_{}", std::process::id()));
    let region = path.join("region");
    std::fs::create_dir_all(&region).unwrap();
    let fixture = |entities: bool, pattern: bool| {
        let blocks = [
            ("chest", "chest", 4, 15, 8, ("facing", "south")),
            ("blue_bed", "bed", 6, 15, 8, ("part", "foot")),
            ("white_banner", "banner", 8, 15, 8, ("rotation", "0")),
        ];
        let mut nbt = Vec::new();
        nbt_tag_header(&mut nbt, 10, "");
        nbt_tag_header(&mut nbt, 9, "sections");
        nbt.push(10);
        nbt.extend_from_slice(&1i32.to_be_bytes());
        nbt_tag_byte(&mut nbt, "Y", 0);
        nbt_tag_header(&mut nbt, 10, "block_states");
        nbt_tag_header(&mut nbt, 9, "palette");
        nbt.push(10);
        nbt.extend_from_slice(&4i32.to_be_bytes());
        nbt_tag_string(&mut nbt, "Name", "minecraft:air");
        nbt.push(0);
        let mut words = [0u64; 256];
        for (i, &(name, _, x, y, z, (key, value))) in blocks.iter().enumerate() {
            nbt_tag_string(&mut nbt, "Name", &format!("minecraft:{name}"));
            nbt_tag_header(&mut nbt, 10, "Properties");
            nbt_tag_string(&mut nbt, key, value);
            nbt.extend_from_slice(&[0, 0]);
            words[y * 16 + z] |= (i as u64 + 1) << (x * 4);
        }
        nbt_tag_header(&mut nbt, 12, "data");
        nbt.extend_from_slice(&256i32.to_be_bytes());
        for word in words {
            nbt.extend_from_slice(&word.to_be_bytes());
        }
        nbt.extend_from_slice(&[0, 0]);
        if entities {
            nbt_tag_header(&mut nbt, 9, "block_entities");
            nbt.push(10);
            nbt.extend_from_slice(&3i32.to_be_bytes());
            for (_, kind, x, y, z, _) in blocks {
                nbt_tag_string(&mut nbt, "id", &format!("minecraft:{kind}"));
                for (key, value) in [("x", x), ("y", y), ("z", z)] {
                    nbt_tag_int(&mut nbt, key, value as i32);
                }
                if pattern && kind == "banner" {
                    nbt_tag_header(&mut nbt, 9, "patterns");
                    nbt.push(10);
                    nbt.extend_from_slice(&1i32.to_be_bytes());
                    nbt_tag_string(&mut nbt, "pattern", "minecraft:stripe_center");
                    nbt_tag_string(&mut nbt, "color", "red");
                    nbt.push(0);
                }
                nbt.push(0);
            }
        }
        nbt.push(0);
        std::fs::write(region.join("r.0.0.mca"), make_single_chunk_mca(&nbt)).unwrap();
        load_world(&path, Some(&assets)).unwrap()
    };
    let camera = Camera {
        x: 6.5,
        y: 17.0,
        z: 14.0,
        yaw: 180.0,
        pitch: 10.0,
        fov: 55.0,
        width: 320,
        height: 200,
        night_vision: false,
        view_distance: None,
    };
    let fallback = render_png(&fixture(false, false), Some(&assets), camera).unwrap();
    let plain = fixture(true, false);
    assert!(
        plain.max_y >= 16,
        "standing banner crosses the section boundary"
    );
    let plain = render_png(&plain, Some(&assets), camera).unwrap();
    let patterned = render_png(&fixture(true, true), Some(&assets), camera).unwrap();
    assert!(
        fallback != plain,
        "block-entity geometry must replace the fallback"
    );
    assert!(plain != patterned, "banner patterns must change pixels");
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn sign_faces_render_their_own_four_lines() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let path = std::env::temp_dir().join(format!("mc_render_signs_{}", std::process::id()));
    let region = path.join("region");
    std::fs::create_dir_all(&region).unwrap();
    let render = |face: &str| {
        let mut nbt = Vec::new();
        nbt_tag_header(&mut nbt, 10, "");
        nbt_tag_header(&mut nbt, 9, "sections");
        nbt.push(10);
        nbt.extend_from_slice(&1i32.to_be_bytes());
        nbt_tag_byte(&mut nbt, "Y", 0);
        nbt_tag_header(&mut nbt, 10, "block_states");
        nbt_tag_header(&mut nbt, 9, "palette");
        nbt.push(10);
        nbt.extend_from_slice(&2i32.to_be_bytes());
        for name in ["minecraft:air", "minecraft:oak_sign"] {
            nbt_tag_string(&mut nbt, "Name", name);
            nbt.push(0);
        }
        nbt_tag_header(&mut nbt, 12, "data");
        nbt.extend_from_slice(&256i32.to_be_bytes());
        for i in 0..256 {
            let word: u64 = if i == 8 { 1 << 32 } else { 0 };
            nbt.extend_from_slice(&word.to_be_bytes());
        }
        nbt.extend_from_slice(&[0, 0]);
        nbt_tag_header(&mut nbt, 9, "block_entities");
        nbt.push(10);
        nbt.extend_from_slice(&1i32.to_be_bytes());
        nbt_tag_string(&mut nbt, "id", "minecraft:sign");
        nbt_tag_int(&mut nbt, "x", 8);
        nbt_tag_int(&mut nbt, "y", 0);
        nbt_tag_int(&mut nbt, "z", 8);
        nbt_tag_header(&mut nbt, 10, face);
        nbt_tag_string(&mut nbt, "color", "red");
        nbt_tag_byte(&mut nbt, "has_glowing_text", 1);
        nbt_tag_header(&mut nbt, 9, "messages");
        nbt.push(8);
        nbt.extend_from_slice(&4i32.to_be_bytes());
        for line in [r#""AA""#, r#""A""#, r#""A""#, r#""AAAA""#] {
            nbt_write_str(&mut nbt, line);
        }
        nbt.extend_from_slice(&[0, 0, 0]);
        std::fs::write(region.join("r.0.0.mca"), make_single_chunk_mca(&nbt)).unwrap();
        let scene = load_world(&path, Some(&assets)).unwrap();
        let text = &scene.chunks[&(0, 0)].displays;
        if face != "ignored" {
            assert_eq!(text[0].model.as_ref().unwrap().elements.len(), 4);
        }
        let front = Camera {
            x: 8.5,
            y: 0.75,
            z: 10.0,
            yaw: 180.0,
            pitch: 0.0,
            fov: 38.0,
            width: 160,
            height: 160,
            night_vision: false,
            view_distance: None,
        };
        let back = Camera {
            z: 7.0,
            yaw: 0.0,
            ..front
        };
        [front, back].map(|camera| render_png(&scene, Some(&assets), camera).unwrap())
    };
    let [blank_front, blank_back] = render("ignored");
    let [front, back] = render("front_text");
    assert_ne!(front, blank_front);
    assert_eq!(back, blank_back);
    let [front, back] = render("back_text");
    assert_eq!(front, blank_front);
    assert_ne!(back, blank_back);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn sign_rotation_and_hanging_supports_change_geometry() {
    use std::collections::BTreeMap;

    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let model = |name: &str, property: &str, value: &str| {
        assets
            .resolve_model(
                name,
                &BTreeMap::from([(property.into(), value.into())]),
                &format!("{name}:{value}"),
            )
            .unwrap()
    };
    let south = model("minecraft:oak_sign", "rotation", "0");
    let turned = model("minecraft:oak_sign", "rotation", "1");
    assert!(turned.elements[0].bounds.min_z < south.elements[0].bounds.min_z);
    let straight = model("minecraft:oak_hanging_sign", "attached", "false");
    let angled = model("minecraft:oak_hanging_sign", "attached", "true");
    let wall = model("minecraft:oak_wall_hanging_sign", "facing", "south");
    assert_eq!(straight.elements.len(), 3);
    assert_ne!(straight.elements[1].inv_mat.0, angled.elements[1].inv_mat.0);
    assert_eq!(wall.elements.len(), 4);
}

#[test]
fn empty_region_files_load_without_warnings() {
    let dir = std::env::temp_dir().join(format!("mc_render_empty_mca_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("world/region")).unwrap();
    std::fs::create_dir_all(dir.join("world/entities")).unwrap();
    let mca = integrity_chunk(3955, &[(&["minecraft:stone"], None)]);
    std::fs::write(dir.join("world/region/r.0.0.mca"), &mca).unwrap();
    // Minecraft keeps 0-byte region files for regions with nothing saved.
    std::fs::write(dir.join("world/region/r.1.0.mca"), []).unwrap();
    std::fs::write(dir.join("world/entities/r.0.0.mca"), []).unwrap();
    let scene = load_world(&dir, None).unwrap();
    assert_ne!(scene.block_id_at(0, 0, 0), 0, "terrain missing");
    assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn air_only_world_and_light_cap_are_reported() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let air = TestSection::new(0, vec![("minecraft:air", &[])]);
    let scene = load_test_world("air_only", &[air], Some(1), &assets);
    assert!(
        scene
            .warnings
            .iter()
            .any(|w| w.contains("world has no blocks")),
        "{:?}",
        scene.warnings
    );

    let mut lit = TestSection::new(
        0,
        vec![("minecraft:air", &[]), ("minecraft:glowstone", &[])],
    );
    for i in 0..600 {
        lit.set(i % 16, i / 256, (i / 16) % 16, 1);
    }
    let scene = load_test_world("light_cap", &[lit], None, &assets);
    assert!(
        scene
            .warnings
            .iter()
            .any(|w| w.contains("88 light sources over the 512-per-chunk limit")),
        "{:?}",
        scene.warnings
    );
}

// ---- Light, translucency, fluids and biome tint (T-567) ----

type Props = &'static [(&'static str, &'static str)];

struct TestSection {
    y: i8,
    palette: Vec<(&'static str, Props)>,
    /// 4096 palette indices (`(ly << 8) | (lz << 4) | lx`), empty for a uniform section.
    blocks: Vec<u16>,
    sky: Option<u8>,
    block_light: Option<u8>,
    /// Biome palette plus 64 cell indices (`(y4 << 4) | (z4 << 2) | x4`).
    biomes: Option<(Vec<&'static str>, Vec<u8>)>,
}

impl TestSection {
    fn new(y: i8, palette: Vec<(&'static str, Props)>) -> Self {
        Self {
            y,
            palette,
            blocks: vec![0; 4096],
            sky: None,
            block_light: None,
            biomes: None,
        }
    }

    fn set(&mut self, x: usize, ly: usize, z: usize, id: u16) {
        self.blocks[(ly << 8) | (z << 4) | x] = id;
    }

    fn floor(&mut self, ly: usize, id: u16) {
        for z in 0..16 {
            for x in 0..16 {
                self.set(x, ly, z, id);
            }
        }
    }
}

fn pack_indices(indices: &[u16], palette_len: usize, min_bits: usize) -> Vec<i64> {
    let bits = ((usize::BITS - (palette_len - 1).leading_zeros()) as usize).max(min_bits);
    let per = 64 / bits;
    indices
        .chunks(per)
        .map(|group| {
            let mut word = 0u64;
            for (k, &v) in group.iter().enumerate() {
                word |= u64::from(v) << (k * bits);
            }
            word as i64
        })
        .collect()
}

fn nbt_long_array(out: &mut Vec<u8>, name: &str, words: &[i64]) {
    nbt_tag_header(out, 12, name);
    out.extend_from_slice(&(words.len() as i32).to_be_bytes());
    for w in words {
        out.extend_from_slice(&w.to_be_bytes());
    }
}

fn nbt_light(out: &mut Vec<u8>, name: &str, level: u8) {
    nbt_tag_header(out, 7, name);
    out.extend_from_slice(&2048i32.to_be_bytes());
    out.extend(std::iter::repeat_n(level | (level << 4), 2048));
}

fn chunk_nbt(sections: &[TestSection], is_light_on: Option<i8>) -> Vec<u8> {
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_int(&mut nbt, "xPos", 0);
    nbt_tag_int(&mut nbt, "zPos", 0);
    if let Some(flag) = is_light_on {
        nbt_tag_byte(&mut nbt, "isLightOn", flag);
    }
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&(sections.len() as i32).to_be_bytes());
    for s in sections {
        nbt_tag_byte(&mut nbt, "Y", s.y);
        nbt_tag_header(&mut nbt, 10, "block_states");
        nbt_tag_header(&mut nbt, 9, "palette");
        nbt.push(10);
        nbt.extend_from_slice(&(s.palette.len() as i32).to_be_bytes());
        for (name, props) in &s.palette {
            nbt_tag_string(&mut nbt, "Name", name);
            if !props.is_empty() {
                nbt_tag_header(&mut nbt, 10, "Properties");
                for (k, v) in *props {
                    nbt_tag_string(&mut nbt, k, v);
                }
                nbt.push(0);
            }
            nbt.push(0);
        }
        if s.palette.len() > 1 {
            nbt_long_array(
                &mut nbt,
                "data",
                &pack_indices(&s.blocks, s.palette.len(), 4),
            );
        }
        nbt.push(0);
        if let Some((palette, cells)) = &s.biomes {
            nbt_tag_header(&mut nbt, 10, "biomes");
            nbt_tag_header(&mut nbt, 9, "palette");
            nbt.push(8);
            nbt.extend_from_slice(&(palette.len() as i32).to_be_bytes());
            for name in palette {
                nbt_write_str(&mut nbt, name);
            }
            if palette.len() > 1 {
                let cells: Vec<u16> = cells.iter().map(|&c| u16::from(c)).collect();
                nbt_long_array(&mut nbt, "data", &pack_indices(&cells, palette.len(), 1));
            }
            nbt.push(0);
        }
        if let Some(level) = s.sky {
            nbt_light(&mut nbt, "SkyLight", level);
        }
        if let Some(level) = s.block_light {
            nbt_light(&mut nbt, "BlockLight", level);
        }
        nbt.push(0);
    }
    nbt.push(0);
    nbt
}

fn write_region_zip(name: &str, chunk: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("mc_render_{name}_{}.zip", std::process::id()));
    let mut zw = ZipWriter::new(std::fs::File::create(&path).unwrap());
    zw.start_file("region/r.0.0.mca", SimpleFileOptions::default())
        .unwrap();
    zw.write_all(&make_single_chunk_mca(chunk)).unwrap();
    zw.finish().unwrap();
    path
}

fn load_test_world(
    name: &str,
    sections: &[TestSection],
    is_light_on: Option<i8>,
    assets: &AssetPack,
) -> mc_render::world::WorldScene {
    let path = write_region_zip(name, &chunk_nbt(sections, is_light_on));
    let scene = load_world(&path, Some(assets)).unwrap();
    let _ = std::fs::remove_file(path);
    scene
}

struct Frame {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl Frame {
    fn mean(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> [f64; 3] {
        let mut sum = [0.0; 3];
        let mut n = 0.0;
        for y in y0..y1.min(self.h) {
            for x in x0..x1.min(self.w) {
                for (c, s) in sum.iter_mut().enumerate() {
                    *s += f64::from(self.rgb[(y * self.w + x) * 3 + c]);
                }
                n += 1.0;
            }
        }
        sum.map(|s| s / n)
    }

    fn center(&self) -> [f64; 3] {
        let (cx, cy) = (self.w / 2, self.h / 2);
        self.mean(cx - 6, cy - 6, cx + 6, cy + 6)
    }

    /// Pixels in the box whose blue clearly dominates red (water over stone or wood).
    fn blue_pixels(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> usize {
        let mut n = 0;
        for y in y0..y1 {
            for x in x0..x1 {
                let o = (y * self.w + x) * 3;
                if i32::from(self.rgb[o + 2]) > i32::from(self.rgb[o]) + 30 {
                    n += 1;
                }
            }
        }
        n
    }
}

/// Renders a frame; `MC_RENDER_DUMP_DIR` additionally keeps the PNG for review.
fn render_frame(
    name: &str,
    scene: &mc_render::world::WorldScene,
    assets: &AssetPack,
    camera: Camera,
) -> Frame {
    let png_bytes = render_png(scene, Some(assets), camera).unwrap();
    if let Ok(dir) = std::env::var("MC_RENDER_DUMP_DIR") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(PathBuf::from(dir).join(format!("{name}.png")), &png_bytes).unwrap();
    }
    let mut reader = png::Decoder::new(Cursor::new(&png_bytes))
        .read_info()
        .unwrap();
    let mut rgb = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut rgb).unwrap();
    Frame {
        w: info.width as usize,
        h: info.height as usize,
        rgb,
    }
}

fn cam(x: f64, y: f64, z: f64, yaw: f64, pitch: f64, fov: f64, size: u32) -> Camera {
    Camera {
        x,
        y,
        z,
        yaw,
        pitch,
        fov,
        width: size,
        height: size,
        night_vision: false,
        view_distance: None,
    }
}

fn bake(
    font: &std::sync::Arc<mc_render::assets::FontPack>,
    raw: &str,
    width: f32,
    align: &str,
    opacity: u8,
    shadow: bool,
) -> mc_render::text::BakedText {
    bake_seeded(font, raw, width, align, opacity, shadow, 0)
}

fn bake_seeded(
    font: &std::sync::Arc<mc_render::assets::FontPack>,
    raw: &str,
    width: f32,
    align: &str,
    opacity: u8,
    shadow: bool,
    seed: u64,
) -> mc_render::text::BakedText {
    let extra = rustc_hash::FxHashMap::default();
    mc_render::text::bake_text(
        &mc_render::text::FontSet {
            default: font,
            extra: &extra,
        },
        raw,
        width,
        align,
        opacity,
        shadow,
        seed,
    )
}

fn build_fluid_assets_zip() -> Vec<u8> {
    const CUBE_FACES: &str = r##"{"down":{"texture":"#all"},"up":{"texture":"#all"},
        "north":{"texture":"#all"},"south":{"texture":"#all"},
        "west":{"texture":"#all"},"east":{"texture":"#all"}}"##;
    const TINTED_FACES: &str = r##"{"down":{"texture":"#all","tintindex":0},
        "up":{"texture":"#all","tintindex":0},"north":{"texture":"#all","tintindex":0},
        "south":{"texture":"#all","tintindex":0},"west":{"texture":"#all","tintindex":0},
        "east":{"texture":"#all","tintindex":0}}"##;
    let cube = |faces: &str, tex: &str| {
        format!(
            r#"{{"textures":{{"all":"minecraft:block/{tex}"}},
            "elements":[{{"from":[0,0,0],"to":[16,16,16],"faces":{faces}}}]}}"#
        )
        .into_bytes()
    };
    let state = |model: &str| {
        format!(r#"{{"variants":{{"":{{"model":"minecraft:block/{model}"}}}}}}"#).into_bytes()
    };
    let stairs = format!(
        r#"{{"textures":{{"all":"minecraft:block/oak_planks"}},"elements":[
        {{"from":[0,0,0],"to":[16,8,16],"faces":{CUBE_FACES}}},
        {{"from":[0,8,8],"to":[16,16,16],"faces":{CUBE_FACES}}}]}}"#
    )
    .into_bytes();
    let wire = br##"{"textures":{"all":"minecraft:block/redstone_dust_dot"},
        "elements":[{"from":[0,0.25,0],"to":[16,0.25,16],
        "faces":{"up":{"texture":"#all","tintindex":0}}}]}"##
        .to_vec();
    let files: Vec<(&str, Vec<u8>)> = vec![
        ("assets/minecraft/blockstates/stone.json", state("stone")),
        (
            "assets/minecraft/models/block/stone.json",
            cube(CUBE_FACES, "stone"),
        ),
        (
            "assets/minecraft/blockstates/red_concrete.json",
            state("red_concrete"),
        ),
        (
            "assets/minecraft/models/block/red_concrete.json",
            cube(CUBE_FACES, "red_concrete"),
        ),
        (
            "assets/minecraft/blockstates/grass_block.json",
            state("grass_block"),
        ),
        (
            "assets/minecraft/models/block/grass_block.json",
            cube(TINTED_FACES, "grass_block_top"),
        ),
        (
            "assets/minecraft/blockstates/green_stained_glass.json",
            state("green_stained_glass"),
        ),
        (
            "assets/minecraft/models/block/green_stained_glass.json",
            cube(CUBE_FACES, "green_stained_glass"),
        ),
        (
            "assets/minecraft/blockstates/oak_stairs.json",
            state("oak_stairs"),
        ),
        ("assets/minecraft/models/block/oak_stairs.json", stairs),
        (
            "assets/minecraft/blockstates/redstone_wire.json",
            state("redstone_wire"),
        ),
        ("assets/minecraft/models/block/redstone_wire.json", wire),
        (
            "assets/minecraft/textures/block/stone.png",
            make_solid_png(128, 128, 128, 255),
        ),
        (
            "assets/minecraft/textures/block/red_concrete.png",
            make_solid_png(200, 40, 40, 255),
        ),
        (
            "assets/minecraft/textures/block/oak_planks.png",
            make_solid_png(168, 134, 80, 255),
        ),
        (
            "assets/minecraft/textures/block/grass_block_top.png",
            make_solid_png(255, 255, 255, 255),
        ),
        (
            "assets/minecraft/textures/block/green_stained_glass.png",
            make_solid_png(0, 200, 0, 40),
        ),
        (
            "assets/minecraft/textures/block/redstone_dust_dot.png",
            make_solid_png(255, 255, 255, 255),
        ),
        (
            "assets/minecraft/textures/block/water_still.png",
            make_solid_png(220, 220, 220, 170),
        ),
        (
            "assets/minecraft/textures/block/lava_still.png",
            make_solid_png(255, 100, 0, 255),
        ),
        (
            "assets/minecraft/textures/block/lava_flow.png",
            // A red upstream half and yellow downstream half expose UV rotation.
            make_texture_png(
                &[[255, 0, 0, 255].repeat(128), [255, 255, 0, 255].repeat(128)].concat(),
            ),
        ),
        (
            "assets/minecraft/textures/block/water_flow.png",
            make_solid_png(220, 220, 220, 170),
        ),
    ];
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    for (name, data) in files {
        zw.start_file(name, SimpleFileOptions::default()).unwrap();
        zw.write_all(&data).unwrap();
    }
    zw.finish().unwrap();
    buf.into_inner()
}

fn decor_png(r: u8, g: u8, b: u8) -> Vec<u8> {
    make_solid_png(r, g, b, 255)
}

fn build_decor_assets_zip() -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    let opts = SimpleFileOptions::default();
    let cube_all = br##"{
        "elements":[{
            "from":[0,0,0],"to":[16,16,16],
            "faces":{
                "down":{"texture":"#all"},"up":{"texture":"#all"},
                "north":{"texture":"#all"},"south":{"texture":"#all"},
                "west":{"texture":"#all"},"east":{"texture":"#all"}
            }
        }]
    }"##;
    let spinner = br##"{
        "textures":{
            "n":"test:block/face_n","s":"test:block/face_s",
            "w":"test:block/face_w","e":"test:block/face_e",
            "u":"test:block/face_u","d":"test:block/face_d"
        },
        "elements":[{
            "from":[0,0,0],"to":[16,16,16],
            "rotation":{"origin":[8,8,8],"axis":"x","angle":45},
            "faces":{
                "north":{"texture":"#n"},"south":{"texture":"#s"},
                "west":{"texture":"#w"},"east":{"texture":"#e"},
                "up":{"texture":"#u"},"down":{"texture":"#d"}
            }
        }]
    }"##;
    let files: &[(&str, Vec<u8>)] = &[
        (
            "assets/minecraft/blockstates/widget.json",
            br#"{"variants":{"":{"model":"minecraft:block/widget"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/cube_all.json",
            cube_all.to_vec(),
        ),
        (
            "assets/minecraft/models/block/widget.json",
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/widget_red"}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/air.json",
            br#"{}"#.to_vec(),
        ),
        (
            "assets/minecraft/textures/block/widget_red.png",
            decor_png(255, 0, 0),
        ),
        (
            "assets/minecraft/blockstates/stone.json",
            br#"{"variants":{"":{"model":"minecraft:block/stone"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/stone.json",
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/widget_red"}}"#.to_vec(),
        ),
        (
            "assets/test/blockstates/gadget.json",
            br#"{"variants":{"":{"model":"test:block/gadget"}}}"#.to_vec(),
        ),
        (
            "assets/test/models/block/gadget.json",
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":"test:block/gadget_green"}}"#.to_vec(),
        ),
        (
            "assets/test/textures/block/gadget_green.png",
            decor_png(0, 255, 0),
        ),
        (
            "assets/test/blockstates/blanky.json",
            br#"{"variants":{"":{"model":"test:block/blanky"}}}"#.to_vec(),
        ),
        (
            "assets/test/models/block/blanky.json",
            br#"{"parent":"minecraft:block/air"}"#.to_vec(),
        ),
        (
            "assets/test/blockstates/spinner.json",
            br#"{"variants":{
                "facing=north":{"model":"test:block/spinner"},
                "facing=east":{"model":"test:block/spinner","y":90},
                "facing=south":{"model":"test:block/spinner","y":180,"uvlock":true}
            }}"#
            .to_vec(),
        ),
        (
            "assets/test/models/block/spinner.json",
            spinner.to_vec(),
        ),
        ("assets/test/textures/block/face_n.png", decor_png(255, 0, 0)),
        ("assets/test/textures/block/face_s.png", decor_png(0, 0, 255)),
        ("assets/test/textures/block/face_w.png", decor_png(0, 255, 0)),
        ("assets/test/textures/block/face_e.png", decor_png(255, 255, 0)),
        ("assets/test/textures/block/face_u.png", decor_png(255, 255, 255)),
        ("assets/test/textures/block/face_d.png", decor_png(0, 0, 0)),
        (
            "assets/test/blockstates/fused.json",
            br#"{"variants":{"":{"model":"test:block/fused"}}}"#.to_vec(),
        ),
        (
            "assets/test/models/block/fused.json",
            br#"{"loader":"fusion:model","parent":"minecraft:block/cube_all","textures":{"all":"test:block/fused_base"}}"#.to_vec(),
        ),
        (
            "assets/test/textures/block/fused_base.png",
            decor_png(255, 128, 0),
        ),
        (
            "assets/test/blockstates/meshy.json",
            br#"{"variants":{"":{"model":"test:block/meshy"}}}"#.to_vec(),
        ),
        (
            "assets/test/models/block/meshy.json",
            br#"{
                "loader":"neoforge:composite",
                "children":{"part1":{
                    "loader":"neoforge:obj",
                    "model":"test:models/block/tiny.obj",
                    "textures":{"mat":"test:block/tiny"}
                }},
                "textures":{"particle":"test:block/tiny"}
            }"#
            .to_vec(),
        ),
        (
            "assets/test/models/block/tiny.obj",
            b"o tiny\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl mat\nf 1/1 2/2 3/3 4/4\n".to_vec(),
        ),
        ("assets/test/textures/block/tiny.png", decor_png(0, 0, 255)),
        (
            "assets/test/blockstates/tallpillar.json",
            br#"{"variants":{"":{"model":"test:block/tallpillar"}}}"#.to_vec(),
        ),
        (
            "assets/test/models/block/tallpillar.json",
            br##"{
                "textures":{"all":"test:block/pillar"},
                "elements":[{
                    "from":[0,-16,0],"to":[16,16,16],
                    "faces":{
                        "down":{"texture":"#all"},"up":{"texture":"#all"},
                        "north":{"texture":"#all"},"south":{"texture":"#all"},
                        "west":{"texture":"#all"},"east":{"texture":"#all"}
                    }
                }]
            }"##
            .to_vec(),
        ),
        ("assets/test/textures/block/pillar.png", decor_png(255, 255, 255)),
    ];
    for (name, data) in files {
        zw.start_file(*name, opts).unwrap();
        zw.write_all(data).unwrap();
    }
    zw.finish().unwrap();
    buf.into_inner()
}

fn fluid_assets() -> AssetPack {
    AssetPack::from_bytes(build_fluid_assets_zip()).unwrap()
}

#[test]
fn fluid_levels_share_sloped_edges_and_rotate_the_flow_texture() {
    let assets = fluid_assets();
    let mut sec = TestSection::new(
        4,
        vec![
            ("minecraft:air", &[]),
            ("minecraft:lava", &[("level", "0")]),
            ("minecraft:lava", &[("level", "3")]),
            ("minecraft:lava", &[("level", "7")]),
        ],
    );
    for x in 7..=9 {
        sec.set(x, 1, 8, (x - 6) as u16);
    }
    let scene = load_test_world("fluid_slope", &[sec], None, &assets);
    let side = render_frame(
        "fluid_side",
        &scene,
        &assets,
        cam(8.5, 65.0, 13.5, 180.0, 0.0, 42.0, 192),
    );
    let top = render_frame(
        "fluid_top",
        &scene,
        &assets,
        cam(8.5, 68.5, 8.5, 180.0, 89.9, 50.0, 192),
    );

    // The middle block spans columns 68..124. Its silhouette must descend
    // inside the block and meet both neighbours without a step or a hole.
    let is_lava = |frame: &Frame, x: usize, y: usize| frame.rgb[(y * frame.w + x) * 3 + 2] < 40;
    let edge = |x| (0..96).find(|&y| is_lava(&side, x, y)).unwrap();
    assert!(edge(115) > edge(77) + 12, "flat middle cell");
    for x in 63..130 {
        assert!(edge(x).abs_diff(edge(x + 1)) <= 2, "step at x={x}");
        assert!(
            (edge(x)..95).all(|y| is_lava(&side, x, y)),
            "side gap at x={x}"
        );
    }
    for y in 84..108 {
        assert!((24..168).all(|x| is_lava(&top, x, y)), "top gap at y={y}");
    }
    let upstream = top.mean(76, 90, 84, 102);
    let downstream = top.mean(108, 90, 116, 102);
    assert!(
        upstream[1] < 10.0 && downstream[1] > 245.0,
        "flow must follow +X"
    );
}

#[test]
fn water_beside_a_stacked_column_reaches_the_full_shared_edge() {
    let assets = fluid_assets();
    let mut sec = TestSection::new(
        4,
        vec![
            ("minecraft:air", &[]),
            ("minecraft:water", &[("level", "0")]),
            ("minecraft:water", &[("level", "7")]),
            ("minecraft:stone", &[]),
        ],
    );
    sec.set(7, 1, 8, 1);
    sec.set(7, 2, 8, 1);
    sec.set(8, 1, 8, 2);
    // A neutral backdrop makes gaps visible through the translucent water.
    for x in 6..=10 {
        for y in 1..=3 {
            sec.set(x, y, 7, 3);
        }
    }
    let scene = load_test_world("water_column", &[sec], None, &assets);
    let frame = render_frame(
        "water_column",
        &scene,
        &assets,
        cam(8.5, 65.0, 13.5, 180.0, 0.0, 42.0, 192),
    );
    // Just inside the shallow cell, the slope starts at y=66 and descends east.
    assert_eq!(frame.blue_pixels(74, 55, 78, 60), 20);
    assert_eq!(frame.blue_pixels(110, 55, 114, 60), 0);
}

#[test]
fn ray_slab_front_hides_the_backdrop_after_crossing_air_cells() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let mut sec = TestSection::new(
        4,
        vec![
            ("minecraft:air", &[]),
            ("minecraft:oak_slab", &[("type", "bottom")]),
            ("minecraft:red_concrete", &[]),
        ],
    );
    for x in 0..16 {
        sec.set(x, 2, 13, 1);
        sec.set(x, 2, 14, 2);
    }
    let scene = load_test_world("slab_front", &[sec], None, &assets);
    let frame = render_frame(
        "slab_front",
        &scene,
        &assets,
        cam(8.5, 66.25, 0.5, 0.0, 0.0, 20.0, 192),
    );
    // The center strip lies entirely inside the front face of the oak slabs.
    let red = frame
        .rgb
        .as_chunks::<3>()
        .0
        .iter()
        .skip(90 * frame.w)
        .take(12 * frame.w)
        .filter(|p| u16::from(p[0]) > 2 * u16::from(p[1]))
        .count();
    assert_eq!(red, 0, "red backdrop visible through solid oak");
}

fn stairs_world(name: &str, waterlogged: &'static str, assets: &AssetPack) -> Frame {
    let props: Props = if waterlogged == "true" {
        &[("waterlogged", "true")]
    } else {
        &[("waterlogged", "false")]
    };
    let mut sec = TestSection::new(
        4,
        vec![
            ("minecraft:air", &[]),
            ("minecraft:stone", &[]),
            ("minecraft:oak_stairs", props),
        ],
    );
    sec.floor(0, 1);
    sec.set(8, 1, 8, 2);
    let scene = load_test_world(name, &[sec], None, assets);
    render_frame(
        name,
        &scene,
        assets,
        cam(8.5, 68.5, 6.0, 0.0, 55.0, 50.0, 64),
    )
}

#[test]
fn waterlogged_stairs_show_water() {
    let assets = fluid_assets();
    let dry = stairs_world("stairs_dry", "false", &assets);
    let wet = stairs_world("stairs_waterlogged", "true", &assets);
    let (dry_blue, wet_blue) = (
        dry.blue_pixels(16, 16, 48, 48),
        wet.blue_pixels(16, 16, 48, 48),
    );
    assert_eq!(dry_blue, 0, "dry stairs must not look wet");
    assert!(
        wet_blue > 20,
        "waterlogged stairs must show water, got {wet_blue} blue pixels"
    );
}

fn grass_world(name: &str, biomes: (Vec<&'static str>, Vec<u8>), assets: &AssetPack) -> Frame {
    let mut sec = TestSection::new(
        4,
        vec![("minecraft:air", &[]), ("minecraft:grass_block", &[])],
    );
    sec.floor(0, 1);
    sec.biomes = Some(biomes);
    let scene = load_test_world(name, &[sec], None, assets);
    render_frame(
        name,
        &scene,
        assets,
        cam(8.0, 78.0, 8.0, 0.0, 89.0, 50.0, 64),
    )
}

#[test]
fn grass_tint_follows_the_chunk_biome() {
    let assets = fluid_assets();
    let plains = grass_world(
        "grass_plains",
        (vec!["minecraft:plains"], vec![0; 64]),
        &assets,
    );
    let desert = grass_world(
        "grass_desert",
        (vec!["minecraft:desert"], vec![0; 64]),
        &assets,
    );
    let (p, d) = (plains.center(), desert.center());
    assert!(
        (p[1] - p[0]) > (d[1] - d[0]) + 20.0,
        "plains must be greener than desert: plains={p:?} desert={d:?}"
    );
    assert!(
        p[2] < p[1] && d[2] < d[0],
        "grass stays yellow-green: {p:?} {d:?}"
    );
}

#[test]
fn grass_tint_changes_across_a_biome_border_inside_one_section() {
    let assets = fluid_assets();
    let mut cells = vec![0u8; 64];
    for (i, cell) in cells.iter_mut().enumerate() {
        *cell = u8::from(i % 4 >= 2); // x4 0..1 plains, x4 2..3 desert
    }
    let frame = grass_world(
        "grass_mixed_biomes",
        (vec!["minecraft:plains", "minecraft:desert"], cells),
        &assets,
    );
    let left = frame.mean(4, 24, 14, 40);
    let right = frame.mean(50, 24, 60, 40);
    // The top-down camera maps +X to the left of the frame: the left strip is
    // the desert half (x4 2..3), the right strip is plains (x4 0..1).
    assert!(
        (right[1] - right[0]) > (left[1] - left[0]) + 20.0,
        "right half is plains, left half is desert: left={left:?} right={right:?}"
    );
}

#[test]
fn redstone_wire_colour_follows_power() {
    let assets = fluid_assets();
    let render = |power: &'static str| {
        let props: Props = if power == "15" {
            &[("power", "15")]
        } else {
            &[("power", "0")]
        };
        let mut sec = TestSection::new(
            4,
            vec![
                ("minecraft:air", &[]),
                ("minecraft:stone", &[]),
                ("minecraft:redstone_wire", props),
            ],
        );
        sec.floor(0, 1);
        for z in 0..16 {
            for x in 0..16 {
                sec.set(x, 1, z, 2);
            }
        }
        let scene = load_test_world(&format!("wire_{power}"), &[sec], None, &assets);
        render_frame(
            &format!("redstone_power_{power}"),
            &scene,
            &assets,
            cam(8.0, 74.0, 8.0, 0.0, 89.0, 50.0, 64),
        )
        .center()
    };
    let (off, on) = (render("0"), render("15"));
    assert!(
        on[0] > off[0] + 40.0 && on[0] > on[1] * 2.0,
        "powered wire must be bright red: off={off:?} on={on:?}"
    );
}

#[test]
fn stacked_translucent_layers_do_not_turn_opaque() {
    let assets = fluid_assets();
    let mut sec = TestSection::new(
        4,
        vec![
            ("minecraft:air", &[]),
            ("minecraft:green_stained_glass", &[]),
            ("minecraft:red_concrete", &[]),
        ],
    );
    for z in (0..16).step_by(2) {
        sec.set(8, 1, z, 1); // eight glass panes with air between them
    }
    sec.set(8, 1, 15, 2);
    let scene = load_test_world("glass_stack", &[sec], None, &assets);
    let frame = render_frame(
        "glass_stack",
        &scene,
        &assets,
        cam(8.5, 65.5, -3.0, 0.0, 0.0, 50.0, 64),
    );
    let (cx, cy) = (frame.w / 2, frame.h / 2);
    let c = frame.mean(cx - 1, cy - 1, cx + 1, cy + 1);
    assert!(
        c[0] > 12.0 && c[1] > c[0],
        "the red wall must show through eight green layers: {c:?}"
    );
}

#[test]
fn light_survives_per_section_and_is_rebuilt_where_missing() {
    let assets = fluid_assets();
    let palette = || vec![("minecraft:air", &[] as Props), ("minecraft:stone", &[])];
    // Section 4: saved light (sky 7). Section 5: absent. Section 6: a platform without light data.
    let mut saved = TestSection::new(4, palette());
    saved.floor(0, 1);
    saved.sky = Some(7);
    saved.block_light = Some(11);
    let mut platform = TestSection::new(6, palette());
    for z in 4..12 {
        for x in 4..12 {
            platform.set(x, 0, z, 1);
        }
    }
    let scene = load_test_world("light_partial", &[saved, platform], None, &assets);

    let (sky, _, ok) = scene.light_at(8, 66, 8);
    assert!(
        ok && sky == 7,
        "saved section keeps its own value, got {sky}"
    );
    let (sky, _, ok) = scene.light_at(8, 97, 8);
    assert!(
        ok && sky == 15,
        "open air above the platform is lit, got {sky}"
    );
    assert_eq!(scene.light_at(8, 79, 8).1, 11);
    assert_eq!(scene.light_at(8, 80, 8).1, 10);
    let (sky, _, ok) = scene.light_at(8, 85, 8);
    // Under the 8x8 platform the sky light diffracts around the edges instead
    // of staying full: clearly rebuilt (not black), but below open-air 15.
    assert!(
        ok && sky >= 7,
        "an air section between others is lit, got {sky}"
    );

    let frame = render_frame(
        "light_partial",
        &scene,
        &assets,
        cam(8.0, 108.0, 8.0, 0.0, 89.0, 50.0, 64),
    );
    let c = frame.center();
    assert!(
        c[0] > 70.0,
        "platform in a section without light data must not be black: {c:?}"
    );
}

#[test]
fn fully_saved_scene_does_not_relight_air_gaps() {
    let assets = fluid_assets();
    let palette = || vec![("minecraft:air", &[] as Props), ("minecraft:stone", &[])];
    let mut lower = TestSection::new(4, palette());
    lower.floor(0, 1);
    lower.sky = Some(15);
    lower.block_light = Some(12);
    let mut upper = TestSection::new(6, palette());
    upper.floor(0, 1);

    let scene = load_test_world("light_full_gap", &[lower, upper], Some(1), &assets);

    // Whole-scene propagation would seed the absent section from the lights below it.
    assert!(!scene.chunks[&(0, 0)].sections.contains_key(&5));
    assert_eq!(scene.light_at(8, 80, 8), (0, 0, true));
}

#[test]
fn trusted_chunk_light_without_arrays_stays_dark() {
    // `isLightOn` chunks omit empty arrays: a missing array means level 0, not "recompute".
    let assets = fluid_assets();
    let mut sec = TestSection::new(
        4,
        vec![("minecraft:air", &[] as Props), ("minecraft:stone", &[])],
    );
    sec.floor(0, 1);
    sec.sky = Some(15);
    let mut cave = TestSection::new(3, vec![("minecraft:stone", &[] as Props)]);
    cave.blocks.clear();
    let scene = load_test_world("light_trusted", &[sec, cave], Some(1), &assets);
    assert_eq!(scene.light_at(8, 66, 8).0, 15);
    let (sky, blk, _) = scene.light_at(8, 56, 8);
    assert_eq!((sky, blk), (0, 0));
}

#[test]
fn vanilla_light_emitters_use_their_luminance() {
    use mc_render::assets::block_light_level;
    use std::collections::BTreeMap;
    let lvl = |name: &str, props: &[(&str, &str)]| {
        let props: BTreeMap<String, String> = props
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        block_light_level(name, &props)
    };
    assert_eq!(lvl("torch", &[]), 14);
    assert_eq!(lvl("wall_torch", &[]), 14);
    assert_eq!(lvl("soul_torch", &[]), 10);
    assert_eq!(lvl("lantern", &[("hanging", "true")]), 15);
    assert_eq!(lvl("soul_lantern", &[]), 10);
    assert_eq!(lvl("campfire", &[("lit", "true")]), 15);
    assert_eq!(lvl("campfire", &[("lit", "false")]), 0);
    assert_eq!(lvl("soul_campfire", &[("lit", "true")]), 10);
    assert_eq!(lvl("candle", &[("lit", "true"), ("candles", "3")]), 9);
    assert_eq!(lvl("redstone_torch", &[("lit", "true")]), 7);
    assert_eq!(lvl("redstone_torch", &[("lit", "false")]), 0);
    assert_eq!(lvl("redstone_lamp", &[("lit", "false")]), 0);
    assert_eq!(lvl("furnace", &[("lit", "true")]), 13);
    assert_eq!(lvl("magma_block", &[]), 3);
    assert_eq!(
        lvl("sea_pickle", &[("pickles", "2"), ("waterlogged", "true")]),
        9
    );
    assert_eq!(
        lvl("sea_pickle", &[("pickles", "2"), ("waterlogged", "false")]),
        0
    );
    assert_eq!(lvl("respawn_anchor", &[("charges", "2")]), 7);
    assert_eq!(lvl("large_amethyst_bud", &[]), 4);
    assert_eq!(lvl("copper_bulb", &[("lit", "true")]), 15);
    assert_eq!(lvl("exposed_copper_bulb", &[("lit", "true")]), 12);
    assert_eq!(lvl("stone", &[]), 0);
}

fn decor_model(
    assets: &AssetPack,
    name: &str,
    props: &[(&str, &str)],
) -> Option<std::sync::Arc<mc_render::assets::BakedModel>> {
    use std::collections::BTreeMap;
    let props: BTreeMap<String, String> = props
        .iter()
        .map(|(k, v)| ((*k).into(), (*v).into()))
        .collect();
    assets.resolve_model(name, &props, &format!("{name}:{props:?}"))
}

#[test]
fn decor_mod_blocks_resolve_exactly_or_stay_missing() {
    let assets = AssetPack::from_bytes(build_decor_assets_zip()).unwrap();
    // `test:widget` has no blockstate: the same-named `minecraft:widget`
    // must not leak in as a wrong-mod model.
    assert!(decor_model(&assets, "test:widget", &[]).is_none());
    let mine = decor_model(&assets, "minecraft:widget", &[]).unwrap();
    assert!(!mine.invisible);
    assert_eq!(
        mine.elements[0].faces[mc_render::assets::FACE_NORTH]
            .tex
            .as_ref()
            .unwrap()
            .pix[0]
            .r,
        255
    );
    // Exact same-namespace resolution keeps working.
    let gadget = decor_model(&assets, "test:gadget", &[]).unwrap();
    assert!(!gadget.invisible);
    assert_eq!(
        gadget.elements[0].faces[mc_render::assets::FACE_NORTH]
            .tex
            .as_ref()
            .unwrap()
            .pix[0]
            .g,
        255
    );
    // An air-parent (intentionally blank) model is invisible, not a cube.
    let blanky = decor_model(&assets, "test:blanky", &[]).unwrap();
    assert!(blanky.invisible);
    assert!(blanky.elements.is_empty() && blanky.tris.is_empty());
    // Fusion connecting models render their base texture at minimum.
    let fused = decor_model(&assets, "test:fused", &[]).unwrap();
    assert!(!fused.invisible && fused.elements.len() == 1);
    assert_eq!(
        fused.elements[0].faces[mc_render::assets::FACE_UP]
            .tex
            .as_ref()
            .unwrap()
            .pix[0]
            .r,
        255
    );
    // Composite custom-mesh children bake to triangle soup with UVs.
    let meshy = decor_model(&assets, "test:meshy", &[]).unwrap();
    assert!(!meshy.invisible && meshy.tris.len() == 2);
    assert_eq!(meshy.tris[0].tex.as_ref().unwrap().pix[0].b, 255);
}

#[test]
fn decor_element_rotation_matches_discrete_variant_rotation() {
    let assets = AssetPack::from_bytes(build_decor_assets_zip()).unwrap();
    let north = decor_model(&assets, "test:spinner", &[("facing", "north")]).unwrap();
    let face = |m: &std::sync::Arc<mc_render::assets::BakedModel>, fi: usize| {
        m.elements[0].faces[fi].tex.as_ref().unwrap().pix[0]
    };
    // Sanity: unrotated element shows its own north (red) face to the north.
    assert_eq!(
        (
            face(&north, mc_render::assets::FACE_NORTH).r,
            face(&north, mc_render::assets::FACE_NORTH).g
        ),
        (255, 0)
    );
    // y=90 permutes facings like the rotation-free path: baked west (green)
    // ends up on world north, even with a 45-degree element rotation.
    let east = decor_model(&assets, "test:spinner", &[("facing", "east")]).unwrap();
    let px = face(&east, mc_render::assets::FACE_NORTH);
    assert_eq!(
        (px.r, px.g, px.b),
        (0, 255, 0),
        "variant rotation must permute facings with element rotation"
    );
    // uvlock=false rotates top-face UVs with the variant...
    assert_eq!(
        east.elements[0].faces[mc_render::assets::FACE_UP].uv_rot,
        90
    );
    // ...while uvlock=true keeps them locked.
    let south = decor_model(&assets, "test:spinner", &[("facing", "south")]).unwrap();
    assert_eq!(
        south.elements[0].faces[mc_render::assets::FACE_UP].uv_rot,
        0
    );
}

fn build_decor_world_zip(path: &std::path::PathBuf) {
    // Section Y=4: stone floor at y=64, tallpillar (geometry dips into y=65)
    // at (6,66,6), intentionally-blank box at (5,65,5).
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_header(&mut nbt, 3, "xPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 3, "zPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&1i32.to_be_bytes());
    {
        nbt_tag_header(&mut nbt, 1, "Y");
        nbt.push(4);
        nbt_tag_header(&mut nbt, 10, "block_states");
        {
            nbt_tag_header(&mut nbt, 9, "palette");
            nbt.push(10);
            nbt.extend_from_slice(&4i32.to_be_bytes());
            let entries: &[(&str, &[(&str, &str)])] = &[
                ("minecraft:air", &[]),
                ("minecraft:stone", &[]),
                ("test:tallpillar", &[]),
                ("test:blanky", &[]),
            ];
            for (name, props) in entries {
                nbt_tag_header(&mut nbt, 8, "Name");
                nbt_write_str(&mut nbt, name);
                if !props.is_empty() {
                    nbt_tag_header(&mut nbt, 10, "Properties");
                    for (k, v) in *props {
                        nbt_tag_header(&mut nbt, 8, k);
                        nbt_write_str(&mut nbt, v);
                    }
                    nbt.push(0);
                }
                nbt.push(0);
            }
            let mut blocks = [0u16; 4096];
            for z in 0..16 {
                for x in 0..16 {
                    blocks[(z << 4) | x] = 1;
                }
            }
            blocks[(2 << 8) | (6 << 4) | 6] = 2;
            blocks[(1 << 8) | (5 << 4) | 5] = 3;
            nbt_tag_header(&mut nbt, 12, "data");
            nbt.extend_from_slice(&256i32.to_be_bytes());
            for chunk16 in blocks.as_chunks::<16>().0 {
                let mut word = 0u64;
                for (k, &v) in chunk16.iter().enumerate() {
                    word |= ((v as u64) & 0xf) << (k * 4);
                }
                nbt.extend_from_slice(&(word as i64).to_be_bytes());
            }
            nbt.push(0);
        }
        nbt.push(0);
    }
    nbt.push(0);
    let region_mca = make_single_chunk_mca(&nbt);
    let file = std::fs::File::create(path).unwrap();
    let mut zw = ZipWriter::new(file);
    let opts = SimpleFileOptions::default();
    zw.start_file("world/region/r.0.0.mca", opts).unwrap();
    zw.write_all(&region_mca).unwrap();
    zw.finish().unwrap();
}

fn center_pixel(png: &[u8]) -> [u8; 3] {
    let mut reader = png::Decoder::new(Cursor::new(png)).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size()];
    reader.next_frame(&mut pixels).unwrap();
    let (w, h) = (reader.info().width as usize, reader.info().height as usize);
    let i = ((h / 2) * w + w / 2) * 3;
    [pixels[i], pixels[i + 1], pixels[i + 2]]
}

#[test]
fn decor_protruding_geometry_renders_from_neighbor_voxel() {
    let assets = AssetPack::from_bytes(build_decor_assets_zip()).unwrap();
    let tmp = std::env::temp_dir().join(format!("mc_render_decor_{}.zip", std::process::id()));
    build_decor_world_zip(&tmp);
    let scene = load_world(&tmp, Some(&assets)).unwrap();
    // The blank box is intentionally empty: air id, never a fallback cube.
    assert_eq!(scene.block_id_at(5, 65, 5), 0);
    // The pillar dips a full block below its own voxel: the air voxel below
    // must index it.
    let refs = scene.overhang_index.get(&(6, 65, 6));
    assert!(refs.is_some_and(|r| r == &vec![(6, 66, 6)]));
    let camera = Camera {
        x: 6.5,
        y: 65.5,
        z: 2.5,
        yaw: 0.0,
        pitch: 0.0,
        fov: 60.0,
        width: 96,
        height: 96,
        night_vision: false,
        view_distance: None,
    };
    let [r, g, b] = center_pixel(&render_png(&scene, Some(&assets), camera).unwrap());
    assert!(
        r > 140 && g > 140 && b > 140 && r.abs_diff(g) < 40 && g.abs_diff(b) < 40,
        "protruding pillar face must render bright gray, got [{r},{g},{b}]"
    );
    std::fs::remove_file(tmp).unwrap();
}

// ---- Time of day and weather (T-573) ----

fn fnv1a(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn stone_palette() -> Vec<(&'static str, Props)> {
    vec![("minecraft:air", &[] as Props), ("minecraft:stone", &[])]
}

/// One stone floor with sky light 15 (no block light), a second one 32 blocks
/// higher lit like a torch area (sky 15, block 14), 8 blocks wide at `x >= 8`.
fn lit_and_unlit_floors(name: &str, assets: &AssetPack) -> mc_render::world::WorldScene {
    let mut unlit = TestSection::new(4, stone_palette());
    unlit.floor(0, 1);
    unlit.sky = Some(15);
    unlit.block_light = Some(0);
    let mut lit = TestSection::new(6, stone_palette());
    for z in 0..16 {
        for x in 8..16 {
            lit.set(x, 0, z, 1);
        }
    }
    lit.sky = Some(15);
    lit.block_light = Some(14);
    // A cave floor with little sky light for the night-vision frame.
    let mut cave = TestSection::new(2, stone_palette());
    cave.floor(0, 1);
    cave.sky = Some(3);
    cave.block_light = Some(0);
    load_test_world(name, &[cave, unlit, lit], None, assets)
}

/// Floor seen straight down: `(unlit, lit)` camera.
fn floor_cams() -> (Camera, Camera) {
    (
        cam(4.5, 80.0, 8.0, 0.0, 89.9, 30.0, 64),
        cam(12.5, 112.0, 8.0, 0.0, 89.9, 30.0, 64),
    )
}

fn luma(c: [f64; 3]) -> f64 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

fn frame_env(
    name: &str,
    scene: &mc_render::world::WorldScene,
    assets: &AssetPack,
    camera: Camera,
    env: Environment,
) -> Frame {
    let png_bytes = render_png_env(scene, Some(assets), camera, env).unwrap();
    if let Ok(dir) = std::env::var("MC_RENDER_DUMP_DIR") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(PathBuf::from(dir).join(format!("{name}.png")), &png_bytes).unwrap();
    }
    let mut reader = png::Decoder::new(Cursor::new(&png_bytes))
        .read_info()
        .unwrap();
    let mut rgb = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut rgb).unwrap();
    Frame {
        w: info.width as usize,
        h: info.height as usize,
        rgb,
    }
}

fn env(time_of_day: Option<f64>, weather: Weather) -> Environment {
    Environment {
        time_of_day,
        weather,
    }
}

fn run_worker(lines: &[serde_json::Value], assets: &AssetPack) -> Vec<serde_json::Value> {
    let input: String = lines.iter().map(|l| format!("{l}\n")).collect();
    let mut out = Vec::new();
    run_stdio_loop(Cursor::new(input.as_bytes()), &mut out, Some(assets)).unwrap();
    String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn requests_without_time_or_weather_keep_their_golden_frames() {
    // Hashes of the decoded frames, taken with the v0.5.0 renderer on this scene;
    // the horizon frame since 0.10.0, whose sky follows the client's render distance.
    let assets = fluid_assets();
    let scene = lit_and_unlit_floors("legacy_frames", &assets);
    let horizon = cam(8.5, 66.0, 8.5, 20.0, 12.0, 75.0, 96);
    let up = cam(8.5, 66.0, 8.5, 200.0, -40.0, 75.0, 96);
    let cave = cam(8.5, 40.0, 8.5, 0.0, 80.0, 60.0, 96);
    let mut night_vision = cave;
    night_vision.night_vision = true;
    let golden = [
        ("horizon", horizon, 0x8689_47bb_4844_998b_u64),
        ("up", up, 0xc33b_e06f_23af_9d8c),
        ("cave", cave, 0x7a8e_d986_a52c_4325),
        ("night_vision", night_vision, 0x73be_9364_0d08_1f25),
    ];
    for (label, camera, hash) in golden {
        let frame = render_frame(label, &scene, &assets, camera);
        assert_eq!(fnv1a(&frame.rgb), hash, "{label} changed");
        // Explicit defaults are the same request.
        let clear = frame_env(label, &scene, &assets, camera, env(None, Weather::Clear));
        assert_eq!(
            fnv1a(&clear.rgb),
            hash,
            "{label} with explicit clear changed"
        );
    }

    // The worker path: no fields, `weather: "clear"` and nulls all keep the legacy sky.
    let path = write_region_zip("legacy_worker", &chunk_nbt(&[], None));
    let shot = |id: &str, extra: serde_json::Value| {
        let mut camera = serde_json::json!({"x": 8.5, "y": 66.0, "z": 8.5, "yaw": 200.0, "pitch": -89.9, "fov": 75.0, "width": 96, "height": 96});
        camera
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::json!({"id": id, "packagePath": path.to_string_lossy(), "camera": camera})
    };
    let lines = run_worker(
        &[
            shot("plain", serde_json::json!({})),
            shot("clear", serde_json::json!({"weather": "clear"})),
            shot(
                "nulls",
                serde_json::json!({"weather": null, "timeOfDay": null}),
            ),
            shot("noon", serde_json::json!({"timeOfDay": 6000})),
        ],
        &assets,
    );
    let _ = std::fs::remove_file(&path);
    let png = |i: usize| lines[i]["pngBase64"].as_str().unwrap().to_owned();
    assert!(lines.iter().all(|l| l["ok"] == true), "{lines:?}");
    assert_eq!(png(0), png(1));
    assert_eq!(png(0), png(2));
    assert_ne!(png(0), png(3), "an explicit time draws the sun");
}

#[test]
fn night_is_darker_but_torch_light_stays_bright() {
    let assets = fluid_assets();
    let scene = lit_and_unlit_floors("night_floors", &assets);
    let (unlit_cam, lit_cam) = floor_cams();
    let shot = |name: &str, camera: Camera, time: f64, weather: Weather| {
        luma(frame_env(name, &scene, &assets, camera, env(Some(time), weather)).center())
    };

    let noon_sky = shot("noon_unlit", unlit_cam, 6000.0, Weather::Clear);
    let night_sky = shot("night_unlit", unlit_cam, 18000.0, Weather::Clear);
    let noon_lit = shot("noon_lit", lit_cam, 6000.0, Weather::Clear);
    let night_lit = shot("night_lit", lit_cam, 18000.0, Weather::Clear);

    assert!(
        night_sky < noon_sky * 0.55,
        "sky-lit terrain must be much darker at night: noon={noon_sky:.1} night={night_sky:.1}"
    );
    assert!(
        night_lit > noon_lit * 0.85 && night_lit > night_sky * 1.8,
        "torch-lit terrain stays bright: noon={noon_lit:.1} night={night_lit:.1} unlit night={night_sky:.1}"
    );

    // Dusk lies between noon and midnight; the day wraps modulo 24000.
    let dusk = shot("dusk_unlit", unlit_cam, 13000.0, Weather::Clear);
    assert!(
        night_sky < dusk && dusk < noon_sky,
        "{night_sky} {dusk} {noon_sky}"
    );
    let wrapped = shot("noon_wrapped", unlit_cam, 30000.0, Weather::Clear);
    assert!((wrapped - noon_sky).abs() < 0.01);
}

#[test]
fn night_vision_still_lifts_dark_places_at_night() {
    let assets = fluid_assets();
    let scene = lit_and_unlit_floors("night_nv", &assets);
    let cave = cam(8.5, 40.0, 8.5, 0.0, 80.0, 60.0, 96);
    let mut night_vision = cave;
    night_vision.night_vision = true;
    let midnight = env(Some(18000.0), Weather::Clear);
    let dark = luma(frame_env("cave_night", &scene, &assets, cave, midnight).center());
    let lifted = luma(frame_env("cave_night_nv", &scene, &assets, night_vision, midnight).center());
    assert!(lifted > dark * 2.0, "dark={dark:.1} lifted={lifted:.1}");
}

#[test]
fn rain_and_thunder_darken_the_world_and_grey_the_sky() {
    let assets = fluid_assets();
    let scene = lit_and_unlit_floors("rain_floors", &assets);
    let (unlit_cam, _) = floor_cams();
    let sky_cam = cam(2.5, 66.0, 8.5, 200.0, -35.0, 75.0, 96);
    let noon = |camera: Camera, weather: Weather, name: &str| {
        frame_env(name, &scene, &assets, camera, env(Some(6000.0), weather))
    };

    let clear = luma(noon(unlit_cam, Weather::Clear, "floor_clear").center());
    let rain = luma(noon(unlit_cam, Weather::Rain, "floor_rain").center());
    let thunder = luma(noon(unlit_cam, Weather::Thunder, "floor_thunder").center());
    assert!(
        thunder < rain && rain < clear * 0.97,
        "clear={clear:.1} rain={rain:.1} thunder={thunder:.1}"
    );

    // Upper sky: blue at noon, grey and darker in rain.
    let top = |f: &Frame| f.mean(0, 0, f.w, f.h / 8);
    let (c, r, t) = (
        top(&noon(sky_cam, Weather::Clear, "sky_clear")),
        top(&noon(sky_cam, Weather::Rain, "sky_rain")),
        top(&noon(sky_cam, Weather::Thunder, "sky_thunder")),
    );
    let saturation = |p: [f64; 3]| p[2] - p[0];
    assert!(
        luma(r) < luma(c) * 0.8 && luma(t) < luma(r),
        "{c:?} {r:?} {t:?}"
    );
    assert!(saturation(r) < saturation(c) * 0.6, "{c:?} {r:?}");

    // Weather without a time keeps the noon world.
    let implicit = frame_env(
        "implicit",
        &scene,
        &assets,
        unlit_cam,
        env(None, Weather::Rain),
    );
    let explicit = noon(unlit_cam, Weather::Rain, "explicit");
    assert!((luma(implicit.center()) - luma(explicit.center())).abs() < 0.01);
}

#[test]
fn sun_moon_and_stars_follow_the_clock() {
    let assets = fluid_assets();
    let scene = lit_and_unlit_floors("sky_bodies", &assets);
    let zenith = cam(2.5, 66.0, 8.5, 0.0, -89.9, 20.0, 64);
    let centre = |time: Option<f64>, weather: Weather| {
        frame_env("zenith", &scene, &assets, zenith, env(time, weather)).center()
    };
    let legacy = centre(None, Weather::Clear);
    let sun = centre(Some(6000.0), Weather::Clear);
    let moon = centre(Some(18000.0), Weather::Clear);
    assert!(
        sun[0] > 240.0 && sun[0] > legacy[0] + 80.0,
        "sun overhead at noon: {sun:?}"
    );
    assert!(
        moon[0] > 150.0 && moon[2] < 255.0,
        "moon overhead at midnight: {moon:?}"
    );
    // Rain hides the sun behind the overcast sky.
    let hidden = centre(Some(6000.0), Weather::Rain);
    assert!(hidden[0] < 150.0, "{hidden:?}");
    // The sun sits in the east at sunrise and in the west at sunset.
    let east = cam(8.5, 66.0, 8.5, -90.0, -5.0, 60.0, 64);
    let west = cam(8.5, 66.0, 8.5, 90.0, -5.0, 60.0, 64);
    let at = |camera: Camera, t: f64| {
        luma(
            frame_env(
                "horizon",
                &scene,
                &assets,
                camera,
                env(Some(t), Weather::Clear),
            )
            .center(),
        )
    };
    assert!(at(east, 0.0) > at(west, 0.0) + 20.0);
    assert!(at(west, 12000.0) > at(east, 12000.0) + 20.0);
}

#[test]
fn worker_parses_time_and_weather_and_rejects_unknown_weather() {
    let assets = fluid_assets();
    let path = write_region_zip("weather_worker", &chunk_nbt(&[], None));
    let shot = |id: &str, extra: serde_json::Value| {
        let mut camera = serde_json::json!({"x": 8.5, "y": 66.0, "z": 8.5, "pitch": -89.9, "width": 64, "height": 64});
        camera
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::json!({"id": id, "packagePath": path.to_string_lossy(), "camera": camera})
    };
    let lines = run_worker(
        &[
            shot(
                "rain",
                serde_json::json!({"weather": "rain", "timeOfDay": 18000}),
            ),
            shot(
                "rain-again",
                serde_json::json!({"timeOfDay": 18000.0, "weather": "rain"}),
            ),
            shot(
                "wrapped",
                serde_json::json!({"weather": "rain", "timeOfDay": 18000 + 24000}),
            ),
            shot("clear", serde_json::json!({"timeOfDay": 18000})),
            shot("bad", serde_json::json!({"weather": "snow"})),
        ],
        &assets,
    );
    let _ = std::fs::remove_file(&path);
    let png = |i: usize| lines[i]["pngBase64"].as_str().unwrap().to_owned();
    assert_eq!(png(0), png(1));
    assert_eq!(png(0), png(2));
    assert_ne!(png(0), png(3), "rain changes the night sky");
    assert_eq!(lines[4]["ok"], false);
    assert!(
        lines[4]["error"].as_str().unwrap().contains("snow"),
        "{:?}",
        lines[4]
    );
}

fn ink(tex: &mc_render::assets::TexImage) -> Vec<(u8, u8, u8, u8)> {
    tex.pix.iter().map(|t| (t.r, t.g, t.b, t.a)).collect()
}

#[test]
fn obfuscated_text_differs_but_keeps_width() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let font = assets.font().unwrap();
    let plain = bake(&font, r#"{"text":"AAAAAAAAAA"}"#, 200.0, "left", 255, false);
    let seed = 1234u64;
    let obf = bake_seeded(
        &font,
        r#"{"text":"AAAAAAAAAA","obfuscated":true}"#,
        200.0,
        "left",
        255,
        false,
        seed,
    );
    assert_eq!(
        plain.width_px, obf.width_px,
        "obfuscation swaps glyphs, never advances"
    );
    assert_ne!(
        ink(&plain.tex),
        ink(&obf.tex),
        "obfuscated text must differ from the plain text"
    );
    // Deterministic per seed: the bake keeps one stable frame.
    let again = bake_seeded(
        &font,
        r#"{"text":"AAAAAAAAAA","obfuscated":true}"#,
        200.0,
        "left",
        255,
        false,
        seed,
    );
    assert_eq!(ink(&obf.tex), ink(&again.tex));
}

#[test]
fn component_font_changes_pixels_and_falls_back() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let font = assets.font().unwrap();
    let alt = assets
        .font_for("minecraft:alt")
        .expect("pack ships minecraft:alt");
    let extra = rustc_hash::FxHashMap::from_iter([("minecraft:alt".to_owned(), alt)]);
    let fonts = mc_render::text::FontSet {
        default: &font,
        extra: &extra,
    };
    let bake_with =
        |raw: &str| mc_render::text::bake_text(&fonts, raw, 200.0, "left", 255, false, 0);
    let plain = bake_with(r#"{"text":"A"}"#);
    let alted = bake_with(r#"{"text":"A","font":"minecraft:alt"}"#);
    assert_ne!(
        ink(&plain.tex),
        ink(&alted.tex),
        "minecraft:alt must render its own glyphs"
    );
    assert_ne!(plain.width_px, alted.width_px);
    let missing = bake_with(r#"{"text":"A","font":"minecraft:nope"}"#);
    assert_eq!(
        ink(&plain.tex),
        ink(&missing.tex),
        "unknown font ids fall back to default"
    );
}

fn make_bidi_font_png() -> Vec<u8> {
    // 32x8, four cells: full ink (A), left-half ink (B), top-half ink (alef),
    // bottom-half ink (bet) — distinct patterns and advances (9, 5, 9, 9).
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, 32, 8);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().unwrap();
    let mut data = vec![0u8; 32 * 8 * 4];
    let mut px = |x: usize, y: usize| {
        let o = (y * 32 + x) * 4;
        data[o..o + 4].copy_from_slice(&[255, 255, 255, 255]);
    };
    for y in 0..8 {
        for x in 0..8 {
            px(x, y);
        }
        for x in 8..12 {
            px(x, y);
        }
        for x in 16..24 {
            if y < 4 {
                px(x, y);
            }
        }
        for x in 24..32 {
            if y >= 4 {
                px(x, y);
            }
        }
    }
    w.write_image_data(&data).unwrap();
    drop(w);
    out
}

// --- weighted variants, multipart negation, fusion models, cullface ---

const CUBE_ALL: &str = r##"{"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
    "down":{"texture":"#all"},"up":{"texture":"#all"},"north":{"texture":"#all"},
    "south":{"texture":"#all"},"west":{"texture":"#all"},"east":{"texture":"#all"}}}]}"##;

fn zip_of(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    for (name, data) in files {
        zw.start_file(*name, SimpleFileOptions::default()).unwrap();
        zw.write_all(data).unwrap();
    }
    zw.finish().unwrap();
    buf.into_inner()
}

/// PNG of `tiles` square 16x16 tiles side by side, each one solid colour.
fn make_strip_png(tiles: &[[u8; 3]]) -> Vec<u8> {
    let mut out = Vec::new();
    let width = 16 * tiles.len() as u32;
    let mut enc = png::Encoder::new(&mut out, width, 16);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().unwrap();
    let mut data = Vec::new();
    for _ in 0..16 {
        for [r, g, b] in tiles {
            for _ in 0..16 {
                data.extend_from_slice(&[*r, *g, *b, 255]);
            }
        }
    }
    w.write_image_data(&data).unwrap();
    drop(w);
    out
}

fn build_bidi_assets_zip() -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    let opts = SimpleFileOptions::default();
    let files: &[(&str, Vec<u8>)] = &[
        (
            "assets/minecraft/font/default.json",
            br#"{"providers":[
                {"type":"space","advances":{" ":4}},
                {"type":"bitmap","file":"minecraft:font/bidi.png","ascent":7,
                 "chars":["AB\u05d0\u05d1"] }
            ]}"#
            .to_vec(),
        ),
        (
            "assets/minecraft/textures/font/bidi.png",
            make_bidi_font_png(),
        ),
    ];
    for (name, data) in files {
        zw.start_file(*name, opts).unwrap();
        zw.write_all(data).unwrap();
    }
    zw.finish().unwrap();
    buf.into_inner()
}

/// First-glyph texel rect of a left-aligned single-line bake.
fn first_glyph_rect(baked: &mc_render::text::BakedText, glyph_w_px: f32) -> Vec<(u8, u8, u8, u8)> {
    let k = mc_render::text::OVERSAMPLE;
    let cols = (glyph_w_px * k as f32).round() as usize;
    let rows = (mc_render::text::LINE_ADVANCE_PX * k as f32).round() as usize;
    let mut out = Vec::new();
    for y in 0..rows {
        for x in 0..cols {
            let t = baked.tex.pix[y * baked.tex.w + x];
            out.push((t.r, t.g, t.b, t.a));
        }
    }
    out
}

#[test]
fn rtl_runs_render_in_visual_order() {
    let assets = AssetPack::from_bytes(build_bidi_assets_zip()).unwrap();
    let font = assets.font().unwrap();
    // Logical order alef,bet must paint as bet,alef (mirrored).
    let ab = bake(&font, r#"{"text":"אב"}"#, 200.0, "left", 255, false);
    let alef = bake(&font, r#"{"text":"א"}"#, 200.0, "left", 255, false);
    let bet = bake(&font, r#"{"text":"ב"}"#, 200.0, "left", 255, false);
    assert_eq!(ab.width_px, alef.width_px + bet.width_px);
    assert_eq!(
        first_glyph_rect(&ab, bet.width_px),
        first_glyph_rect(&bet, bet.width_px),
        "the RTL run must start with the last logical glyph"
    );
    assert_ne!(
        first_glyph_rect(&ab, bet.width_px),
        first_glyph_rect(&alef, bet.width_px),
        "guard: the two glyphs really differ"
    );
}

#[test]
fn text_opacity_threshold_matches_vanilla() {
    // minecraft.wiki/w/Display: 0..=3 render fully opaque, 4..=26 discard
    // the text entirely.
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let font = assets.font().unwrap();
    for op in [4u8, 8, 26] {
        let baked = bake(&font, r#"{"text":"A"}"#, 200.0, "left", op, false);
        assert!(
            !baked.tex.pix.iter().any(|t| t.a > 0),
            "opacity {op} must discard the text"
        );
    }
    for op in [0u8, 1, 2, 3] {
        let baked = bake(&font, r#"{"text":"A"}"#, 200.0, "left", op, false);
        assert_eq!(
            baked.tex.pix.iter().map(|t| t.a).max(),
            Some(255),
            "opacity {op} must render fully opaque"
        );
    }
}

fn build_text_world_zip(
    path: &PathBuf,
    ceiling: bool,
    write_entities: impl FnOnce(&mut Vec<u8>) -> i32,
) {
    // Flat stone floor at y=64 (section Y=4, ly=0); optional stone ceiling at
    // y=67 over x 0..8 (casts a sky-light shadow on the left half).
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_header(&mut nbt, 3, "xPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 3, "zPos");
    nbt.extend_from_slice(&0i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&1i32.to_be_bytes());
    {
        nbt_tag_header(&mut nbt, 1, "Y");
        nbt.push(4);
        nbt_tag_header(&mut nbt, 10, "block_states");
        {
            nbt_tag_header(&mut nbt, 9, "palette");
            nbt.push(10);
            nbt.extend_from_slice(&2i32.to_be_bytes());
            for name in ["minecraft:air", "minecraft:stone"] {
                nbt_tag_header(&mut nbt, 8, "Name");
                nbt_write_str(&mut nbt, name);
                nbt.push(0);
            }
            let mut blocks = [0u16; 4096];
            for z in 0..16 {
                for x in 0..16 {
                    blocks[(z << 4) | x] = 1;
                }
            }
            if ceiling {
                for z in 0..16 {
                    for x in 0..8 {
                        blocks[(3 << 8) | (z << 4) | x] = 1;
                    }
                }
            }
            nbt_tag_header(&mut nbt, 12, "data");
            nbt.extend_from_slice(&256i32.to_be_bytes());
            for chunk16 in blocks.as_chunks::<16>().0 {
                let mut word = 0u64;
                for (k, &v) in chunk16.iter().enumerate() {
                    word |= ((v as u64) & 0xf) << (k * 4);
                }
                nbt.extend_from_slice(&(word as i64).to_be_bytes());
            }
            nbt.push(0);
        }
        nbt.push(0);
    }
    nbt.push(0);
    let region_mca = make_single_chunk_mca(&nbt);

    let mut inner = Vec::new();
    let count = write_entities(&mut inner);
    let mut ent = Vec::new();
    nbt_tag_header(&mut ent, 10, "");
    nbt_tag_header(&mut ent, 9, "Entities");
    ent.push(10);
    ent.extend_from_slice(&count.to_be_bytes());
    ent.extend_from_slice(&inner);
    ent.push(0);
    let ent_mca = make_single_chunk_mca(&ent);

    let file = std::fs::File::create(path).unwrap();
    let mut zw = ZipWriter::new(file);
    let opts = SimpleFileOptions::default();
    zw.start_file("world/region/r.0.0.mca", opts).unwrap();
    zw.write_all(&region_mca).unwrap();
    zw.start_file("world/entities/r.0.0.mca", opts).unwrap();
    zw.write_all(&ent_mca).unwrap();
    zw.finish().unwrap();
}

fn decode_rgb(png: &[u8]) -> (usize, usize, Vec<u8>) {
    let mut reader = png::Decoder::new(Cursor::new(png)).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size()];
    reader.next_frame(&mut pixels).unwrap();
    let (w, h) = (reader.info().width as usize, reader.info().height as usize);
    (w, h, pixels)
}

#[test]
fn display_beyond_view_range_is_absent() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let with =
        std::env::temp_dir().join(format!("mc_render_view_range_{}.zip", std::process::id()));
    let without = std::env::temp_dir().join(format!(
        "mc_render_view_range_empty_{}.zip",
        std::process::id()
    ));
    for (path, text) in [(&with, r#"{"text":"A"}"#), (&without, r#"{"text":""}"#)] {
        build_text_world_zip(path, false, |nbt| {
            nbt_tag_string(nbt, "id", "minecraft:text_display");
            nbt_doubles(nbt, "Pos", &[7.0, 66.0, 8.0]);
            nbt_tag_string(nbt, "text", text);
            nbt_tag_string(nbt, "alignment", "center");
            nbt_tag_int(nbt, "background", 0xFF20_1010u32 as i32);
            // Vanilla: culled past view_range * 64 blocks (3.2 here).
            nbt_tag_float(nbt, "view_range", 0.05);
            nbt.push(0);
            1
        });
    }
    let scene = load_world(&with, Some(&assets)).unwrap();
    assert!(
        !scene.chunks.get(&(0, 0)).unwrap().displays.is_empty(),
        "text display ingested"
    );
    let empty = load_world(&without, Some(&assets)).unwrap();
    // Two blocks away: inside 3.2 blocks, the display renders.
    let near = Camera {
        x: 7.0,
        y: 66.1,
        z: 10.0,
        yaw: 180.0,
        pitch: 0.0,
        fov: 70.0,
        width: 160,
        height: 90,
        night_vision: false,
        view_distance: None,
    };
    assert_ne!(
        render_png(&scene, Some(&assets), near).unwrap(),
        render_png(&empty, Some(&assets), near).unwrap(),
        "display inside view_range must render"
    );
    // Twelve blocks away: past 3.2 blocks, the client culls it.
    let far = Camera { z: 20.0, ..near };
    assert_eq!(
        render_png(&scene, Some(&assets), far).unwrap(),
        render_png(&empty, Some(&assets), far).unwrap(),
        "display beyond view_range must be absent"
    );
    let _ = std::fs::remove_file(&with);
    let _ = std::fs::remove_file(&without);
}

#[test]
fn display_light_is_sampled_at_entity_position() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let path =
        std::env::temp_dir().join(format!("mc_render_entity_light_{}.zip", std::process::id()));
    // Wide opaque-green quad straddling a ceiling shadow edge at x=8; the
    // entity anchor (8,66,8) stands in the open half.
    build_text_world_zip(&path, true, |nbt| {
        nbt_tag_string(nbt, "id", "minecraft:text_display");
        nbt_doubles(nbt, "Pos", &[8.0, 66.0, 8.0]);
        nbt_tag_string(nbt, "text", r#"{"text":"AAAAAAAAAAAAAAAAAAAA"}"#);
        nbt_tag_string(nbt, "alignment", "center");
        nbt_tag_int(nbt, "background", 0xFF00_C800u32 as i32);
        // Discard-range opacity: background-only quad, no text-ink edges.
        nbt_tag_byte(nbt, "text_opacity", 8);
        nbt.push(0);
        1
    });
    let scene = load_world(&path, Some(&assets)).unwrap();
    let cam = Camera {
        x: 8.0,
        y: 66.2,
        z: 10.5,
        yaw: 180.0,
        pitch: 0.0,
        fov: 70.0,
        width: 160,
        height: 90,
        night_vision: false,
        view_distance: None,
    };
    let (w, h, px) = decode_rgb(&render_png(&scene, Some(&assets), cam).unwrap());
    let mut sides = [Vec::new(), Vec::new()];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let (r, g, b) = (px[i], px[i + 1], px[i + 2]);
            // Green-dominant pixels are the display background under light;
            // stone floor and sky never pass this filter.
            if g > 20 && u16::from(g) > u16::from(r) * 3 / 2 && u16::from(g) > u16::from(b) * 3 / 2
            {
                sides[usize::from(x >= w / 2)].push((r, g, b));
            }
        }
    }
    let mean = |v: &[(u8, u8, u8)]| {
        let n = v.len() as f32;
        (
            v.iter().map(|&(r, _, _)| f32::from(r)).sum::<f32>() / n,
            v.iter().map(|&(_, g, _)| f32::from(g)).sum::<f32>() / n,
            v.iter().map(|&(_, _, b)| f32::from(b)).sum::<f32>() / n,
        )
    };
    assert!(
        sides[0].len() > 100 && sides[1].len() > 100,
        "quad must cover both halves ({} vs {})",
        sides[0].len(),
        sides[1].len()
    );
    let (lr, lg, lb) = mean(&sides[0]);
    let (rr, rg, rb) = mean(&sides[1]);
    for (l, r, ch) in [(lr, rr, "r"), (lg, rg, "g"), (lb, rb, "b")] {
        assert!(
            (l - r).abs() <= 5.0,
            "one light value per entity: {ch} means differ ({l} vs {r})"
        );
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn glow_color_override_is_counted_not_drawn() {
    let assets = AssetPack::from_bytes(build_display_assets_zip()).unwrap();
    let path = std::env::temp_dir().join(format!("mc_render_glow_override_{}", std::process::id()));
    write_display_entities(&path, 2, |nbt| {
        nbt_tag_string(nbt, "id", "minecraft:text_display");
        nbt_doubles(nbt, "Pos", &[8.0, 6.0, 8.0]);
        nbt_tag_string(nbt, "text", r#"{"text":"A"}"#);
        nbt_tag_byte(nbt, "Glowing", 1);
        nbt_tag_int(nbt, "glow_color_override", 5);
        nbt.push(0);
        nbt_tag_string(nbt, "id", "minecraft:text_display");
        nbt_doubles(nbt, "Pos", &[9.0, 6.0, 8.0]);
        nbt_tag_string(nbt, "text", r#"{"text":"A"}"#);
        nbt.push(0);
    });
    let scene = load_world(&path, Some(&assets)).unwrap();
    assert_eq!(
        serde_json::to_value(scene.entity_warnings).unwrap()["ignoredGlowColorOverride"],
        1,
        "Glowing + glow_color_override is counted (never drawn, like vanilla text)"
    );
    std::fs::remove_dir_all(path).unwrap();
}

// ---- T-584 camera fixes ----

/// Wide renderer limits: width 64..3840, height 64..2160,
/// FOV 25..120, pitch clamped to ±89.9 (the MCP-facing caps live in the CP).
#[test]
fn normalized_clamps_to_4k_limits() {
    let cam = Camera {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        yaw: 0.0,
        pitch: 90.0,
        fov: 500.0,
        width: 9999,
        height: 10,
        night_vision: false,
        view_distance: None,
    }
    .normalized();
    assert_eq!((cam.width, cam.height), (3840, 64));
    assert_eq!(cam.fov, 120.0);
    assert_eq!(cam.pitch, 89.9);
    let cam = Camera {
        pitch: -100.0,
        fov: 0.0,
        width: 0,
        height: 0,
        ..cam
    }
    .normalized();
    assert_eq!((cam.width, cam.height), (1280, 720));
    assert_eq!(cam.fov, 75.0);
    assert_eq!(cam.pitch, -89.9);
}

/// A camera ~275 blocks above the floor is beyond the old 256-block ray cap:
/// it must still see fogged terrain, not pure sky.
#[test]
fn far_camera_beyond_old_ray_cap_still_sees_terrain() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let tmp = std::env::temp_dir().join(format!("mc_render_far_{}.zip", std::process::id()));
    build_synthetic_world_zip(&tmp);
    let scene = load_world(&tmp, Some(&assets)).unwrap();
    let terrain = Camera {
        x: 8.5,
        y: 340.0,
        z: 8.5,
        yaw: 0.0,
        pitch: 89.9,
        fov: 60.0,
        width: 480,
        height: 360,
        night_vision: false,
        view_distance: None,
    };
    // Same downward ray far from any terrain: the pure-sky reference.
    let sky = Camera {
        x: 800.0,
        z: 800.0,
        ..terrain
    };
    let terrain_png = render_png(&scene, Some(&assets), terrain).unwrap();
    let sky_png = render_png(&scene, Some(&assets), sky).unwrap();
    assert_ne!(
        terrain_png, sky_png,
        "a camera 275 blocks out must see terrain, not pure sky"
    );
    let [tr, tg, tb] = center_pixel(&terrain_png);
    let [sr, sg, sb] = center_pixel(&sky_png);
    let drift = (tr as i16 - sr as i16).abs()
        + (tg as i16 - sg as i16).abs()
        + (tb as i16 - sb as i16).abs();
    assert!(
        drift > 0,
        "fogged terrain must shift the center pixel, got [{tr},{tg},{tb}] vs sky [{sr},{sg},{sb}]"
    );
    std::fs::remove_file(&tmp).unwrap();
}

/// Eye (8.5, 64.5, 8.5) sits inside the stone floor: looking down must show
/// the void sky below, not the eye voxel's stone texture.
#[test]
fn eye_inside_stone_sees_past_the_eye_voxel() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let tmp = std::env::temp_dir().join(format!("mc_render_eye_{}.zip", std::process::id()));
    build_synthetic_world_zip(&tmp);
    let scene = load_world(&tmp, Some(&assets)).unwrap();
    assert_eq!(scene.block_id_at(8, 64, 8), 1, "eye must sit in stone");
    let down = Camera {
        x: 8.5,
        y: 64.5,
        z: 8.5,
        yaw: 0.0,
        pitch: 89.9,
        fov: 60.0,
        width: 480,
        height: 360,
        night_vision: false,
        view_distance: None,
    };
    let [r, g, b] = center_pixel(&render_png(&scene, Some(&assets), down).unwrap());
    assert!(
        b > r + 30 && b > g + 20,
        "eye in stone looking down must see void sky, got [{r},{g},{b}]"
    );
    std::fs::remove_file(&tmp).unwrap();
}

/// The worker echoes the camera actually used (wide renderer clamps) plus the
/// basis vectors that turn a pixel into a world-space ray.
#[test]
fn worker_echoes_clamped_camera_and_ray_basis() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let tmp = std::env::temp_dir().join(format!("mc_render_echo_{}.zip", std::process::id()));
    build_synthetic_world_zip(&tmp);
    let request = serde_json::json!({
        "id": "echo",
        "packagePath": tmp.to_string_lossy(),
        "camera": {"x": 8.5, "y": 70.0, "z": 2.0, "yaw": 0.0, "pitch": 90.0, "fov": 500.0, "width": 9999, "height": 10},
    });
    let mut response = Vec::new();
    run_stdio_loop(
        Cursor::new(request.to_string()),
        &mut response,
        Some(&assets),
    )
    .unwrap();
    let response: serde_json::Value = serde_json::from_slice(&response).unwrap();
    assert_eq!(response["ok"], true);
    let cam = &response["camera"];
    assert_eq!(cam["width"], 3840, "width clamps to the renderer max");
    assert_eq!(cam["height"], 64, "height clamps to the renderer min");
    assert_eq!(cam["fov"], 120.0, "fov clamps to the renderer max");
    assert_eq!(cam["pitch"], 89.9, "pitch 90 renders as 89.9 and echoes so");
    let basis = &response["cameraBasis"];
    assert_eq!(basis["width"], 3840);
    assert_eq!(basis["height"], 64);
    assert_eq!(basis["fov"], 120.0);
    for key in ["eye", "forward", "right", "up"] {
        assert_eq!(
            basis[key].as_array().map(|a| a.len()),
            Some(3),
            "basis.{key} is a vec3"
        );
    }
    // Pitch 90 clamps to 89.9 (straight down): forward is -Y, right stays -X.
    let fwd = basis["forward"].as_array().unwrap();
    assert!(
        fwd[1].as_f64().unwrap() < -0.99,
        "forward ≈ -Y, got {fwd:?}"
    );
    let png = STANDARD
        .decode(response["pngBase64"].as_str().unwrap())
        .unwrap();
    let dec = png::Decoder::new(Cursor::new(&png));
    let mut reader = dec.read_info().unwrap();
    let mut pixels = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((info.width, info.height), (3840, 64));
    std::fs::remove_file(&tmp).unwrap();
}

fn cube_model(texture: &str) -> Vec<u8> {
    format!(r#"{{"parent":"minecraft:block/cube_all","textures":{{"all":"{texture}"}}}}"#)
        .into_bytes()
}

/// World with one section (Y=4, blocks y = 64..79) holding `blocks` as
/// `(x, y, z, palette index)`; palette index 0 must be air.
fn write_blocks_world(
    path: &std::path::Path,
    palette: &[&str],
    blocks: &[(usize, usize, usize, u16)],
) {
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&1i32.to_be_bytes());
    nbt_tag_header(&mut nbt, 1, "Y");
    nbt.push(4);
    nbt_tag_header(&mut nbt, 10, "block_states");
    nbt_tag_header(&mut nbt, 9, "palette");
    nbt.push(10);
    nbt.extend_from_slice(&(palette.len() as i32).to_be_bytes());
    for name in palette {
        nbt_tag_header(&mut nbt, 8, "Name");
        nbt_write_str(&mut nbt, name);
        nbt.push(0);
    }
    let mut cells = [0u16; 4096];
    for &(x, y, z, id) in blocks {
        cells[(y << 8) | (z << 4) | x] = id;
    }
    nbt_tag_header(&mut nbt, 12, "data");
    nbt.extend_from_slice(&256i32.to_be_bytes());
    for chunk in cells.as_chunks::<16>().0 {
        let mut word = 0u64;
        for (k, &v) in chunk.iter().enumerate() {
            word |= (u64::from(v) & 0xf) << (k * 4);
        }
        nbt.extend_from_slice(&(word as i64).to_be_bytes());
    }
    nbt.push(0); // block_states
    nbt.push(0); // section
    nbt.push(0); // root
    let file = std::fs::File::create(path).unwrap();
    let mut zw = ZipWriter::new(file);
    zw.start_file("world/region/r.0.0.mca", SimpleFileOptions::default())
        .unwrap();
    zw.write_all(&make_single_chunk_mca(&nbt)).unwrap();
    zw.finish().unwrap();
}

fn temp_world(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mc_render_{name}_{}.zip", std::process::id()))
}

fn face_colour(model: &mc_render::assets::BakedModel, face: usize) -> [u8; 3] {
    let texel = model.elements[0].faces[face].tex.as_ref().unwrap().pix[0];
    [texel.r, texel.g, texel.b]
}

#[test]
fn weighted_variants_differ_by_position_and_stay_deterministic() {
    let assets = AssetPack::from_bytes(zip_of(&[
        (
            "assets/minecraft/blockstates/wobble.json",
            br#"{"variants":{"":[
                {"model":"minecraft:block/wobble_red"},
                {"model":"minecraft:block/wobble_blue"}]}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/block/cube_all.json",
            CUBE_ALL.as_bytes().to_vec(),
        ),
        (
            "assets/minecraft/models/block/wobble_red.json",
            cube_model("minecraft:block/red"),
        ),
        (
            "assets/minecraft/models/block/wobble_blue.json",
            cube_model("minecraft:block/blue"),
        ),
        (
            "assets/minecraft/textures/block/red.png",
            make_solid_png(200, 20, 20, 255),
        ),
        (
            "assets/minecraft/textures/block/blue.png",
            make_solid_png(20, 20, 200, 255),
        ),
    ]))
    .unwrap();
    let path = temp_world("weighted_variants");
    let mut blocks = Vec::new();
    for z in 0..16 {
        for x in 0..16 {
            blocks.push((x, 0, z, 1));
        }
    }
    write_blocks_world(&path, &["minecraft:air", "minecraft:wobble"], &blocks);

    // The variant is picked at render time from the block position, so all blocks
    // share one def: look at pixels instead, straight down at the whole floor.
    let shot = || {
        let scene = load_world(&path, Some(&assets)).unwrap();
        render_png(
            &scene,
            Some(&assets),
            Camera {
                x: 8.0,
                y: 104.0,
                z: 8.0,
                yaw: 0.0,
                pitch: 90.0,
                fov: 28.0,
                width: 64,
                height: 64,
                night_vision: false,
                view_distance: None,
            },
        )
        .unwrap()
    };
    let first = shot();
    let again = shot();
    assert_eq!(first, again, "the pick must depend on the position only");
    let mut reader = png::Decoder::new(Cursor::new(&first)).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size()];
    reader.next_frame(&mut pixels).unwrap();
    let mut reds = 0;
    let mut blues = 0;
    for px in pixels.as_chunks::<3>().0 {
        if px[0] > 150 {
            reds += 1;
        } else if px[2] > 150 {
            blues += 1;
        }
    }
    assert!(
        reds > 40 && blues > 40,
        "both variants must appear over 256 positions, got {reds} red / {blues} blue pixels"
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn multipart_when_supports_negated_values() {
    let assets = AssetPack::from_bytes(zip_of(&[
        (
            "assets/minecraft/blockstates/rail_post.json",
            br#"{"multipart":[
                {"apply":{"model":"minecraft:block/post"}},
                {"when":{"north":"!none"},"apply":{"model":"minecraft:block/arm"}},
                {"when":{"south":"!none|low"},"apply":{"model":"minecraft:block/arm"}}]}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/block/post.json",
            br##"{"textures":{"t":"minecraft:block/red"},"elements":[{"from":[6,0,6],"to":[10,16,10],
                "faces":{"up":{"texture":"#t"}}}]}"##
                .to_vec(),
        ),
        (
            "assets/minecraft/models/block/arm.json",
            br##"{"textures":{"t":"minecraft:block/red"},"elements":[{"from":[7,0,0],"to":[9,8,8],
                "faces":{"up":{"texture":"#t"}}}]}"##
                .to_vec(),
        ),
        ("assets/minecraft/textures/block/red.png", make_solid_png(200, 20, 20, 255)),
    ]))
    .unwrap();
    let parts = |north: &str, south: &str| {
        let props = [("north", north), ("south", south)]
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .into_iter()
            .collect();
        assets
            .resolve_model("minecraft:rail_post", &props, &format!("{north}/{south}"))
            .unwrap()
            .elements
            .len()
    };
    assert_eq!(
        parts("none", "none"),
        1,
        "the post alone without connections"
    );
    assert_eq!(parts("low", "none"), 2, "`!none` matches a connected side");
    assert_eq!(parts("none", "tall"), 2, "`!none|low` matches `tall`");
    assert_eq!(parts("none", "low"), 1, "`!none|low` must not match `low`");
}

#[test]
fn fusion_models_render_their_base_tile_and_unresolved_ones_are_reported() {
    let strip = make_strip_png(&[
        [200, 20, 20],
        [20, 200, 20],
        [20, 20, 200],
        [90, 90, 90],
        [0, 0, 0],
    ]);
    let assets = AssetPack::from_bytes(zip_of(&[
        (
            "assets/minecraft/blockstates/beams.json",
            br#"{"variants":{"":{"model":"minecraft:block/beams"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/blockstates/orphan.json",
            br#"{"variants":{"":{"model":"minecraft:block/orphan"}}}"#.to_vec(),
        ),
        ("assets/minecraft/models/block/cube_all.json", CUBE_ALL.as_bytes().to_vec()),
        (
            "assets/minecraft/models/block/beams.json",
            br#"{"loader":"fusion:model","type":"fusion:connecting","parent":"minecraft:block/cube_all",
                "connections":{"side":{"type":"fusion:match_block","block":"minecraft:beams"}},
                "textures":{"all":"minecraft:block/beams"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/block/orphan.json",
            br#"{"loader":"fusion:model","type":"fusion:connecting","parent":"minecraft:block/gone",
                "textures":{"all":"minecraft:block/beams"}}"#
                .to_vec(),
        ),
        ("assets/minecraft/textures/block/beams.png", strip),
    ]))
    .unwrap();

    let beams = assets
        .resolve_model("minecraft:beams", &Default::default(), "beams")
        .unwrap();
    assert!(!beams.invisible && !beams.fusion_unresolved);
    let tex = beams.elements[0].faces[mc_render::assets::FACE_UP]
        .tex
        .as_ref()
        .unwrap();
    assert_eq!(
        (tex.w, tex.h),
        (16, 16),
        "only the first tile of the strip is the base"
    );
    assert_eq!(
        face_colour(&beams, mc_render::assets::FACE_UP),
        [200, 20, 20]
    );

    let orphan = assets
        .resolve_model("minecraft:orphan", &Default::default(), "orphan")
        .unwrap();
    assert!(
        orphan.invisible && orphan.fusion_unresolved,
        "no geometry must not become a cube"
    );

    let path = temp_world("fusion_models");
    write_blocks_world(
        &path,
        &["minecraft:air", "minecraft:beams", "minecraft:orphan"],
        &[(2, 0, 2, 1), (3, 0, 2, 2)],
    );
    let scene = load_world(&path, Some(&assets)).unwrap();
    assert_eq!(scene.block_id_at(3, 64, 2), 0);
    assert_ne!(scene.block_id_at(2, 64, 2), 0);
    assert!(
        scene
            .warnings
            .iter()
            .any(|w| w.starts_with("1 fusion:model block states")),
        "unresolved fusion models must be counted in the warnings: {:?}",
        scene.warnings
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn face_with_cullface_is_not_drawn_next_to_a_solid_neighbour() {
    // The top face (red) hides when the block east of it is opaque; the camera then
    // sees the back of the bottom face (blue) instead.
    let assets = AssetPack::from_bytes(zip_of(&[
        (
            "assets/minecraft/blockstates/stone.json",
            br#"{"variants":{"":{"model":"minecraft:block/stone"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/blockstates/capped.json",
            br#"{"variants":{"":{"model":"minecraft:block/capped"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/cube_all.json",
            CUBE_ALL.as_bytes().to_vec(),
        ),
        (
            "assets/minecraft/models/block/stone.json",
            cube_model("minecraft:block/stone"),
        ),
        (
            "assets/minecraft/models/block/capped.json",
            br##"{"textures":{"top":"minecraft:block/red","bottom":"minecraft:block/blue"},
                "elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
                    "up":{"texture":"#top","cullface":"east"},
                    "down":{"texture":"#bottom"}}}]}"##
                .to_vec(),
        ),
        (
            "assets/minecraft/textures/block/stone.png",
            make_solid_png(128, 128, 128, 255),
        ),
        (
            "assets/minecraft/textures/block/red.png",
            make_solid_png(230, 20, 20, 255),
        ),
        (
            "assets/minecraft/textures/block/blue.png",
            make_solid_png(20, 20, 230, 255),
        ),
    ]))
    .unwrap();
    let render = |east: &[(usize, usize, usize, u16)], name: &str| {
        let path = temp_world(name);
        let mut blocks = vec![(8, 0, 8, 2)];
        blocks.extend_from_slice(east);
        write_blocks_world(
            &path,
            &["minecraft:air", "minecraft:stone", "minecraft:capped"],
            &blocks,
        );
        let scene = load_world(&path, Some(&assets)).unwrap();
        let png = render_png(
            &scene,
            Some(&assets),
            Camera {
                x: 8.5,
                y: 68.0,
                z: 8.5,
                yaw: 0.0,
                pitch: 90.0,
                fov: 40.0,
                width: 48,
                height: 48,
                night_vision: false,
                view_distance: None,
            },
        )
        .unwrap();
        let _ = std::fs::remove_file(path);
        center_pixel(&png)
    };
    let open = render(&[], "cullface_open");
    assert!(
        open[0] > open[2] + 60,
        "top face must show red without a neighbour, got {open:?}"
    );
    let blocked = render(&[(9, 0, 8, 1)], "cullface_blocked");
    assert!(
        blocked[2] > blocked[0] + 60,
        "top face must be culled next to stone, got {blocked:?}"
    );
}

// ---- T-579: item-display overrides, builtin/entity items, handedness ----

fn nbt_float_list(out: &mut Vec<u8>, name: &str, vals: &[f32]) {
    nbt_tag_header(out, 9, name);
    out.push(5);
    out.extend_from_slice(&(vals.len() as i32).to_be_bytes());
    for v in vals {
        out.extend_from_slice(&v.to_be_bytes());
    }
}

fn build_item_audit_assets_zip(with_shield_texture: bool) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    let opts = SimpleFileOptions::default();
    let mut files: Vec<(&str, Vec<u8>)> = vec![
        (
            "assets/minecraft/models/item/generated.json",
            br#"{"parent":"builtin/generated"}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/item/wand.json",
            br#"{"parent":"minecraft:item/generated",
                "textures":{"layer0":"minecraft:item/wand"},
                "display":{"fixed":{"rotation":[0,180,0],"scale":[1,1,1]}},
                "overrides":[
                    {"predicate":{"custom_model_data":1},"model":"item/wand_hot"},
                    {"predicate":{"custom_model_data":2},"model":"item/wand_overcharged"}]}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/wand_hot.json",
            br#"{"parent":"minecraft:item/generated","textures":{"layer0":"minecraft:item/wand_hot"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/wand_overcharged.json",
            br#"{"parent":"minecraft:item/generated","textures":{"layer0":"minecraft:item/wand_overcharged"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/pick.json",
            br#"{"parent":"minecraft:item/generated",
                "textures":{"layer0":"minecraft:item/pick"},
                "overrides":[
                    {"predicate":{"damage":0.5},"model":"item/pick_worn"},
                    {"predicate":{"damaged":1},"model":"item/pick_used"}]}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/pick_worn.json",
            br#"{"parent":"minecraft:item/generated","textures":{"layer0":"minecraft:item/pick_worn"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/pick_used.json",
            br#"{"parent":"minecraft:item/generated","textures":{"layer0":"minecraft:item/pick_used"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/bracer.json",
            br#"{"parent":"minecraft:item/generated",
                "textures":{"layer0":"minecraft:item/wand"},
                "display":{"thirdperson_righthand":{
                    "rotation":[10,20,30],"translation":[1,2,3],"scale":[1,1,1]}}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/gauntlet.json",
            br#"{"parent":"minecraft:item/generated",
                "textures":{"layer0":"minecraft:item/wand"},
                "display":{
                    "thirdperson_righthand":{
                        "rotation":[10,20,30],"translation":[1,2,3],"scale":[1,1,1]},
                    "thirdperson_lefthand":{
                        "rotation":[40,50,60],"translation":[7,8,9],"scale":[2,2,2]}}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/chest.json",
            br#"{"parent":"builtin/entity",
                "textures":{"particle":"block/oak_planks"},
                "display":{"gui":{"rotation":[30,225,0],"scale":[0.625,0.625,0.625]}}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/player_head.json",
            br#"{"parent":"builtin/entity","textures":{"particle":"block/soul_sand"}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/item/shield.json",
            br#"{"parent":"builtin/entity",
                "textures":{"particle":"block/dark_oak_planks"},
                "display":{"thirdperson_righthand":{
                    "rotation":[0,90,0],"translation":[10,6,-4],"scale":[1,1,1]}}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/trident.json",
            br#"{"parent":"builtin/entity","textures":{"particle":"minecraft:item/trident"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/conduit.json",
            br#"{"parent":"builtin/entity","textures":{"particle":"minecraft:block/conduit"}}"#
                .to_vec(),
        ),
        ("assets/minecraft/textures/item/wand.png", make_solid_png(40, 80, 220, 255)),
        ("assets/minecraft/textures/item/wand_hot.png", make_solid_png(220, 40, 40, 255)),
        (
            "assets/minecraft/textures/item/wand_overcharged.png",
            make_solid_png(40, 220, 40, 255),
        ),
        ("assets/minecraft/textures/item/pick.png", make_solid_png(40, 80, 220, 255)),
        ("assets/minecraft/textures/item/pick_worn.png", make_solid_png(220, 40, 40, 255)),
        ("assets/minecraft/textures/item/pick_used.png", make_solid_png(40, 220, 40, 255)),
        (
            "assets/minecraft/textures/entity/chest/normal.png",
            make_solid_png(170, 100, 20, 255),
        ),
        (
            "assets/minecraft/textures/entity/player/wide/steve.png",
            make_solid_png(200, 150, 100, 255),
        ),
        (
            "assets/minecraft/textures/entity/trident.png",
            make_solid_png(150, 150, 160, 255),
        ),
    ];
    if with_shield_texture {
        files.push((
            "assets/minecraft/textures/entity/shield_base_nopattern.png",
            make_solid_png(120, 60, 30, 255),
        ));
    }
    for (name, data) in files {
        zw.start_file(name, opts).unwrap();
        zw.write_all(&data).unwrap();
    }
    zw.finish().unwrap();
    buf.into_inner()
}

/// First face texture colour of a baked item: every fixture item below uses a
/// single solid layer texture, so this identifies the selected model.
fn baked_layer_rgb(baked: &mc_render::assets::BakedItem) -> [u8; 3] {
    let face = &baked.model.elements[0].faces[mc_render::assets::FACE_NORTH];
    let tex = face.tex.as_ref().expect("layer face must be textured");
    [tex.pix[0].r, tex.pix[0].g, tex.pix[0].b]
}

fn wand_stack(cmd: Option<f32>) -> rustc_hash::FxHashMap<String, mc_render::nbt::NbtValue> {
    use mc_render::nbt::NbtValue::{Compound, Float, Int, List};
    let mut stack = rustc_hash::FxHashMap::default();
    stack.insert(
        "id".to_owned(),
        mc_render::nbt::NbtValue::String("minecraft:wand".to_owned()),
    );
    stack.insert("count".to_owned(), Int(1));
    if let Some(cmd) = cmd {
        stack.insert(
            "components".to_owned(),
            Compound(rustc_hash::FxHashMap::from_iter([(
                "minecraft:custom_model_data".to_owned(),
                Compound(rustc_hash::FxHashMap::from_iter([(
                    "floats".to_owned(),
                    List(vec![Float(cmd)]),
                )])),
            )])),
        );
    }
    stack
}

fn pick_stack(
    damage: i32,
    max_damage: i32,
) -> rustc_hash::FxHashMap<String, mc_render::nbt::NbtValue> {
    use mc_render::nbt::NbtValue::{Compound, Int};
    rustc_hash::FxHashMap::from_iter([
        (
            "id".to_owned(),
            mc_render::nbt::NbtValue::String("minecraft:pick".to_owned()),
        ),
        ("count".to_owned(), Int(1)),
        (
            "components".to_owned(),
            Compound(rustc_hash::FxHashMap::from_iter([
                ("minecraft:damage".to_owned(), Int(damage)),
                ("minecraft:max_damage".to_owned(), Int(max_damage)),
            ])),
        ),
    ])
}

#[test]
fn item_override_custom_model_data_selects_last_match() {
    let assets = AssetPack::from_bytes(build_item_audit_assets_zip(true)).unwrap();
    // No component: base model, nothing to honour.
    let plain = assets.resolve_item_stack("minecraft:wand", None, &wand_stack(None));
    assert_eq!(baked_layer_rgb(&plain.baked.unwrap()), [40, 80, 220]);
    assert!(!plain.ignored_cmd);
    assert!(!plain.builtin_unresolved);
    // Below every threshold: base model, but the component was not honoured.
    let low = assets.resolve_item_stack("minecraft:wand", None, &wand_stack(Some(0.0)));
    assert_eq!(baked_layer_rgb(&low.baked.unwrap()), [40, 80, 220]);
    assert!(low.ignored_cmd);
    // First threshold: alternate model, component honoured.
    let hot = assets.resolve_item_stack("minecraft:wand", None, &wand_stack(Some(1.0)));
    assert_eq!(baked_layer_rgb(&hot.baked.unwrap()), [220, 40, 40]);
    assert!(!hot.ignored_cmd);
    // Both thresholds hold: the last matching override wins, like the client.
    let over = assets.resolve_item_stack("minecraft:wand", None, &wand_stack(Some(2.0)));
    assert_eq!(baked_layer_rgb(&over.baked.unwrap()), [40, 220, 40]);
    assert!(!over.ignored_cmd);
    // Legacy int tag feeds the same predicate.
    let mut legacy = wand_stack(None);
    legacy.insert(
        "tag".to_owned(),
        mc_render::nbt::NbtValue::Compound(rustc_hash::FxHashMap::from_iter([(
            "CustomModelData".to_owned(),
            mc_render::nbt::NbtValue::Int(2),
        )])),
    );
    let legacy_hot = assets.resolve_item_stack("minecraft:wand", None, &legacy);
    assert_eq!(baked_layer_rgb(&legacy_hot.baked.unwrap()), [40, 220, 40]);
    assert!(!legacy_hot.ignored_cmd);
}

#[test]
fn item_override_damage_predicates_use_sensible_defaults() {
    let assets = AssetPack::from_bytes(build_item_audit_assets_zip(true)).unwrap();
    // damage 8/10: both `damage:0.5` and `damaged:1` hold, last one wins.
    let worn = assets.resolve_item_stack("minecraft:pick", None, &pick_stack(8, 10));
    assert_eq!(baked_layer_rgb(&worn.baked.unwrap()), [40, 220, 40]);
    // damage 2/10: only `damaged:1` holds.
    let used = assets.resolve_item_stack("minecraft:pick", None, &pick_stack(2, 10));
    assert_eq!(baked_layer_rgb(&used.baked.unwrap()), [40, 220, 40]);
    // Undamaged: no override matches, base model.
    let fresh = assets.resolve_item_stack("minecraft:pick", None, &pick_stack(0, 10));
    assert_eq!(baked_layer_rgb(&fresh.baked.unwrap()), [40, 80, 220]);
}

fn write_wand_entities(path: &std::path::Path, cmds: &[Option<f32>]) {
    write_display_entities(path, cmds.len() as i32, |nbt| {
        for (i, cmd) in cmds.iter().enumerate() {
            nbt_tag_string(nbt, "id", "minecraft:item_display");
            nbt_doubles(nbt, "Pos", &[6.0 + 2.0 * i as f64, 6.0, 8.0]);
            nbt_tag_header(nbt, 10, "item");
            nbt_tag_string(nbt, "id", "minecraft:wand");
            if let Some(cmd) = cmd {
                nbt_tag_header(nbt, 10, "components");
                nbt_tag_header(nbt, 10, "minecraft:custom_model_data");
                nbt_float_list(nbt, "floats", &[*cmd]);
                nbt.push(0);
                nbt.push(0);
            }
            nbt.push(0);
            nbt_tag_string(nbt, "item_display", "none");
            nbt.push(0);
        }
    });
}

#[test]
fn item_display_override_changes_render_and_honours_cmd() {
    let assets = AssetPack::from_bytes(build_item_audit_assets_zip(true)).unwrap();
    let path = std::env::temp_dir().join(format!("mc_render_wand_override_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    write_wand_entities(&path, &[Some(2.0), None]);
    let scene = load_world(&path, Some(&assets)).unwrap();
    assert_eq!(
        serde_json::to_value(scene.entity_warnings).unwrap()["ignoredCustomModelData"]
            .as_u64()
            .unwrap_or(0),
        0,
        "a honoured custom_model_data must not be counted"
    );
    let camera = Camera {
        x: 7.0,
        y: 6.2,
        z: 13.0,
        yaw: 180.0,
        pitch: 0.0,
        fov: 50.0,
        width: 160,
        height: 100,
        night_vision: false,
        view_distance: None,
    };
    let alt = render_png(&scene, Some(&assets), camera).unwrap();
    write_wand_entities(&path, &[Some(0.0), None]);
    let scene = load_world(&path, Some(&assets)).unwrap();
    assert_eq!(
        serde_json::to_value(scene.entity_warnings).unwrap()["ignoredCustomModelData"]
            .as_u64()
            .unwrap_or(0),
        1,
        "an unhonoured custom_model_data still counts"
    );
    // Same camera, same slots: only the override target differs.
    let base = render_png(&scene, Some(&assets), camera).unwrap();
    assert_ne!(
        alt, base,
        "custom_model_data must select the alternate model"
    );
    std::fs::remove_dir_all(path).unwrap();
}

fn write_builtin_item_entities(path: &std::path::Path) {
    write_display_entities(path, 4, |nbt| {
        for (i, id) in [
            "minecraft:chest",
            "minecraft:player_head",
            "minecraft:shield",
            "minecraft:conduit",
        ]
        .iter()
        .enumerate()
        {
            nbt_tag_string(nbt, "id", "minecraft:item_display");
            nbt_doubles(nbt, "Pos", &[6.0 + 2.0 * i as f64, 6.0, 8.0]);
            nbt_tag_header(nbt, 10, "item");
            nbt_tag_string(nbt, "id", id);
            nbt.push(0);
            nbt_tag_string(nbt, "item_display", "none");
            nbt.push(0);
        }
    });
}

#[test]
fn builtin_entity_items_render_as_block_entities_not_cubes() {
    let assets = AssetPack::from_bytes(build_item_audit_assets_zip(true)).unwrap();
    let path = std::env::temp_dir().join(format!("mc_render_builtin_items_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    write_builtin_item_entities(&path);
    let scene = load_world(&path, Some(&assets)).unwrap();
    let warnings = serde_json::to_value(scene.entity_warnings).unwrap();
    // Conduit has no block-entity model: counted once instead of a cube.
    assert_eq!(warnings["unresolvedBuiltinItems"], 1);
    let displays: Vec<_> = scene
        .chunks
        .values()
        .flat_map(|chunk| chunk.displays.iter())
        .collect();
    // Conduit is skipped, the other three render.
    assert_eq!(displays.len(), 3);
    for display in displays {
        let model = display
            .model
            .as_ref()
            .expect("builtin item must resolve a model");
        assert!(!model.elements.is_empty());
        assert!(!model.is_full_cube, "builtin item must not be a unit cube");
        let (w, h, d) = (
            display.bounds.max_x - display.bounds.min_x,
            display.bounds.max_y - display.bounds.min_y,
            display.bounds.max_z - display.bounds.min_z,
        );
        assert!(
            w < 1.0 - 1e-9 || h < 1.0 - 1e-9 || d < 1.0 - 1e-9,
            "builtin item bounds must not be the unit cube: {w} {h} {d}"
        );
    }
    // The builtin/entity display map still applies (chest item keeps gui).
    let chest = assets.resolve_item_stack("minecraft:chest", None, &wand_stack(None));
    let baked = chest
        .baked
        .expect("chest item resolves via block-entity model");
    assert!(baked.display.contains_key("gui"));
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn shield_renders_when_its_texture_is_present() {
    let assets = AssetPack::from_bytes(build_item_audit_assets_zip(true)).unwrap();
    let shield = assets.resolve_item_stack("minecraft:shield", None, &wand_stack(None));
    let baked = shield
        .baked
        .expect("shield resolves with its entity texture");
    assert_eq!(baked.model.elements.len(), 2);
    assert!(!shield.builtin_unresolved);
    assert!(baked.display.contains_key("thirdperson_righthand"));

    let bare = AssetPack::from_bytes(build_item_audit_assets_zip(false)).unwrap();
    let missing = bare.resolve_item_stack("minecraft:shield", None, &wand_stack(None));
    assert!(missing.baked.is_none());
    assert!(missing.builtin_unresolved);
}

#[test]
fn trident_renders_through_static_model() {
    let assets = AssetPack::from_bytes(build_item_audit_assets_zip(true)).unwrap();
    let trident = assets.resolve_item_stack("minecraft:trident", None, &wand_stack(None));
    let baked = trident
        .baked
        .expect("trident resolves with its entity texture");
    assert_eq!(baked.model.elements.len(), 5);
}

#[test]
fn left_hand_display_transform_mirrors() {
    use mc_render::math::Affine3x4;
    let assets = AssetPack::from_bytes(build_item_audit_assets_zip(true)).unwrap();
    // Missing left entry: mirror of the right entry (conjugation by (-1,1,1)).
    let bracer = assets.resolve_item("minecraft:bracer").unwrap();
    let right = bracer.display_matrix("thirdperson_righthand");
    let left = bracer.display_matrix("thirdperson_lefthand");
    let mirror = Affine3x4::scale(-1.0, 1.0, 1.0)
        .mul(&right)
        .mul(&Affine3x4::scale(-1.0, 1.0, 1.0));
    for (got, want) in left.0.iter().zip(mirror.0.iter()) {
        assert!(
            (got - want).abs() < 1e-12,
            "left {left:?} != mirror {mirror:?}"
        );
    }
    // Explicit left entry: used verbatim, never mirrored.
    let gauntlet = assets.resolve_item("minecraft:gauntlet").unwrap();
    let explicit = gauntlet.display_matrix("thirdperson_lefthand");
    let want = Affine3x4::translation(7.0 / 16.0, 8.0 / 16.0, 9.0 / 16.0)
        .mul(&mc_render::assets::euler_xyz(
            40.0_f64.to_radians(),
            50.0_f64.to_radians(),
            60.0_f64.to_radians(),
        ))
        .mul(&Affine3x4::scale(2.0, 2.0, 2.0));
    for (got, want) in explicit.0.iter().zip(want.0.iter()) {
        assert!((got - want).abs() < 1e-12);
    }
    // No entry at all: identity.
    let none = gauntlet.display_matrix("head");
    assert_eq!(none.0, Affine3x4::IDENTITY.0);
}

// ---- Scene cache budget/TTL, biome blending, colormaps, animated frames (T-585) ----

fn make_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(rgba).unwrap();
    drop(writer);
    out
}

fn cache_test_world(name: &str) -> PathBuf {
    let section = TestSection::new(0, vec![("minecraft:stone", &[])]);
    write_region_zip(name, &chunk_nbt(&[section], Some(1)))
}

#[test]
fn scene_cache_second_shot_stays_warm() {
    let path = cache_test_world("cache_warm");
    let cache = mc_render::world::SceneCache::default();
    let first = cache.get(&path, None).expect("first load");
    let second = cache.get(&path, None).expect("second shot");
    assert!(
        std::sync::Arc::ptr_eq(&first, &second),
        "second shot of the same map must reuse the cached scene"
    );
    let stats = cache.stats();
    assert_eq!(
        stats.load_attempts, 1,
        "second shot must not reload: {stats:?}"
    );
    assert_eq!(stats.hits, 1, "second shot must count as a hit: {stats:?}");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn scene_cache_byte_budget_evicts_the_lru_world() {
    use std::time::Duration;
    let cache = mc_render::world::SceneCache::with_limits(
        1,
        Duration::from_secs(600),
        Duration::from_secs(60),
    );
    let a = cache_test_world("cache_evict_a");
    let b = cache_test_world("cache_evict_b");
    let c = cache_test_world("cache_evict_c");
    cache.get(&a, None).unwrap();
    cache.get(&b, None).unwrap();
    cache.get(&c, None).unwrap();
    assert_eq!(cache.stats().load_attempts, 3);
    cache.get(&a, None).unwrap();
    assert_eq!(
        cache.stats().load_attempts,
        4,
        "the world evicted by the byte budget must reload from disk"
    );
    for path in [a, b, c] {
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn scene_cache_failed_load_is_not_retried_within_negative_ttl() {
    use std::time::Duration;
    let path = std::env::temp_dir().join(format!("mc_render_cache_bad_{}.zip", std::process::id()));
    std::fs::write(&path, b"not a zip").unwrap();
    let cache = mc_render::world::SceneCache::with_limits(
        u64::MAX,
        Duration::from_secs(600),
        Duration::from_secs(60),
    );
    let first = match cache.get(&path, None) {
        Err(err) => err,
        Ok(_) => panic!("garbage must fail"),
    };
    let second = match cache.get(&path, None) {
        Err(err) => err,
        Ok(_) => panic!("garbage must fail again"),
    };
    assert_eq!(first, second, "negative cache must replay the same error");
    assert_eq!(
        cache.stats().load_attempts,
        1,
        "failed load must not be retried within the negative TTL"
    );
    std::fs::remove_file(path).unwrap();
}

fn max_channel_step(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn biome_border_has_no_hard_step() {
    // West half plains, east half desert: the column pair across the border must
    // blend instead of stepping straight from one biome colour to the other.
    let mut cells = Vec::with_capacity(64);
    for _ in 0..16 {
        cells.extend_from_slice(&[0, 0, 1, 1]);
    }
    let mut section = TestSection::new(0, vec![("minecraft:stone", &[])]);
    section.biomes = Some((vec!["minecraft:plains", "minecraft:desert"], cells));
    let path = write_region_zip("cache_biome_border", &chunk_nbt(&[section], Some(1)));
    let scene = load_world(&path, None).unwrap();
    std::fs::remove_file(path).unwrap();

    let (x0, x1, y, z) = (7, 8, 8, 8);
    let unblended = max_channel_step(
        scene.biome_at(x0, y, z).grass,
        scene.biome_at(x1, y, z).grass,
    );
    assert!(unblended > 0.05, "test needs two visibly different biomes");
    let blended = max_channel_step(
        scene
            .resolve_tint(mc_render::assets::TintKind::Grass, 0, x0, y, z)
            .unwrap(),
        scene
            .resolve_tint(mc_render::assets::TintKind::Grass, 0, x1, y, z)
            .unwrap(),
    );
    assert!(
        blended < unblended / 2.0,
        "blended border step {blended} must be well below the raw step {unblended}"
    );
}

fn colormap_test_pack(extra: &[(&str, Vec<u8>)]) -> AssetPack {
    let stone_tex = make_solid_png(128, 128, 128, 255);
    let mut files: Vec<(&str, Vec<u8>)> = vec![
        (
            "assets/minecraft/blockstates/stone.json",
            br#"{"variants":{"":{"model":"minecraft:block/stone"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/cube_all.json",
            br##"{"parent":null,"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"down":{"texture":"#all"},"up":{"texture":"#all"},"north":{"texture":"#all"},"south":{"texture":"#all"},"west":{"texture":"#all"},"east":{"texture":"#all"}}]}"##
                .to_vec(),
        ),
        (
            "assets/minecraft/models/block/stone.json",
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/stone"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/textures/block/stone.png",
            stone_tex,
        ),
    ];
    for (name, data) in extra {
        files.push((name, data.clone()));
    }
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    for (name, data) in &files {
        zw.start_file(*name, SimpleFileOptions::default()).unwrap();
        zw.write_all(data).unwrap();
    }
    zw.finish().unwrap();
    AssetPack::from_bytes(buf.into_inner()).unwrap()
}

#[test]
fn grass_tint_comes_from_the_packed_colormap_when_present() {
    // Solid red colormap: every biome must resolve to red through its own climate.
    let red = [255u8, 0, 0, 255].repeat(4 * 4);
    let assets = colormap_test_pack(&[(
        "assets/minecraft/textures/colormap/grass.png",
        make_png(4, 4, &red),
    )]);
    let mut section = TestSection::new(0, vec![("minecraft:stone", &[])]);
    section.biomes = Some((vec!["minecraft:plains"], vec![]));
    let path = write_region_zip("cache_colormap", &chunk_nbt(&[section], Some(1)));
    let scene = load_world(&path, Some(&assets)).unwrap();
    std::fs::remove_file(path).unwrap();
    let tint = scene
        .resolve_tint(mc_render::assets::TintKind::Grass, 0, 8, 8, 8)
        .unwrap();
    assert!(
        (tint[0] - 1.0).abs() < 1e-6 && tint[1].abs() < 1e-6 && tint[2].abs() < 1e-6,
        "grass tint must come from the packed colormap, got {tint:?}"
    );
    // Foliage has no colormap in this pack: the hardcoded triplet stays.
    let foliage = scene
        .resolve_tint(mc_render::assets::TintKind::Foliage, 0, 8, 8, 8)
        .unwrap();
    let plains = mc_render::biome::PLAINS.foliage;
    assert!(
        max_channel_step(foliage, plains) < 1e-6,
        "foliage without a colormap must keep the hardcoded triplet, got {foliage:?}"
    );
}

fn animated_test_pack(strip: Vec<u8>, mcmeta: Option<Vec<u8>>) -> AssetPack {
    let mut files: Vec<(&str, Vec<u8>)> = vec![
        (
            "assets/minecraft/blockstates/anim_test.json",
            br#"{"variants":{"":{"model":"minecraft:block/anim_test"}}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/block/anim_test.json",
            br#"{"parent":"minecraft:block/cube_all","textures":{"all":"minecraft:block/anim_test"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/block/cube_all.json",
            br##"{"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"down":{"texture":"#all"},"up":{"texture":"#all"},"north":{"texture":"#all"},"south":{"texture":"#all"},"west":{"texture":"#all"},"east":{"texture":"#all"}}]}"##
                .to_vec(),
        ),
        (
            "assets/minecraft/textures/block/anim_test.png",
            strip,
        ),
    ];
    if let Some(meta) = mcmeta {
        files.push(("assets/minecraft/textures/block/anim_test.png.mcmeta", meta));
    }
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    for (name, data) in &files {
        zw.start_file(*name, SimpleFileOptions::default()).unwrap();
        zw.write_all(data).unwrap();
    }
    zw.finish().unwrap();
    AssetPack::from_bytes(buf.into_inner()).unwrap()
}

fn frame_pixels(top: [u8; 4], bottom: [u8; 4]) -> Vec<u8> {
    let mut pix = Vec::with_capacity(16 * 32 * 4);
    for _ in 0..16 * 16 {
        pix.extend_from_slice(&top);
    }
    for _ in 0..16 * 16 {
        pix.extend_from_slice(&bottom);
    }
    pix
}

#[test]
fn animated_strip_without_mcmeta_samples_only_frame_zero() {
    let red = [255u8, 0, 0, 255];
    let blue = [0u8, 0, 255, 255];
    let pack = animated_test_pack(make_png(16, 32, &frame_pixels(red, blue)), None);
    let tex = pack.texture("minecraft:block/anim_test").unwrap();
    assert_eq!((tex.w, tex.h), (16, 16), "strip must be cropped to frame 0");
    assert_eq!([tex.pix[0].r, tex.pix[0].g, tex.pix[0].b], [255, 0, 0]);
}

#[test]
fn animated_strip_honours_mcmeta_frame_size_and_first_frame() {
    // 16x20 strip with two 16x10 frames; the mcmeta lists frame 1 first.
    let red = [255u8, 0, 0, 255];
    let blue = [0u8, 0, 255, 255];
    let mut pix = Vec::with_capacity(16 * 20 * 4);
    for _ in 0..16 * 10 {
        pix.extend_from_slice(&red);
    }
    for _ in 0..16 * 10 {
        pix.extend_from_slice(&blue);
    }
    let mcmeta = br#"{"animation":{"height":10,"frames":[1],"frametime":5}}"#.to_vec();
    let pack = animated_test_pack(make_png(16, 20, &pix), Some(mcmeta));
    let tex = pack.texture("minecraft:block/anim_test").unwrap();
    assert_eq!((tex.w, tex.h), (16, 10), "mcmeta must size the frame");
    assert_eq!(
        [tex.pix[0].r, tex.pix[0].g, tex.pix[0].b],
        [0, 0, 255],
        "first listed mcmeta frame wins"
    );
}

// ---- Special blocks, player heads, armor-stand gear, mod paintings (T-581) ----

fn nbt_entities_open(out: &mut Vec<u8>, name: &str, count: i32) {
    nbt_tag_header(out, 9, name);
    out.push(10);
    out.extend_from_slice(&count.to_be_bytes());
}

fn write_special_world(
    name: &str,
    palette: &[(&str, &[(&str, &str)])],
    set: &[(usize, usize, usize, usize)],
    entity_count: i32,
    entities: impl FnOnce(&mut Vec<u8>),
) -> PathBuf {
    let path = std::env::temp_dir().join(format!("mc_render_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(path.join("region")).unwrap();
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&1i32.to_be_bytes());
    nbt_tag_byte(&mut nbt, "Y", 0);
    nbt_tag_header(&mut nbt, 10, "block_states");
    nbt_tag_header(&mut nbt, 9, "palette");
    nbt.push(10);
    nbt.extend_from_slice(&(palette.len() as i32).to_be_bytes());
    for (block, props) in palette {
        nbt_tag_string(&mut nbt, "Name", block);
        if !props.is_empty() {
            nbt_tag_header(&mut nbt, 10, "Properties");
            for (key, value) in *props {
                nbt_tag_string(&mut nbt, key, value);
            }
            nbt.push(0);
        }
        nbt.push(0);
    }
    let mut words = [0u64; 256];
    for (index, x, y, z) in set {
        words[y * 16 + z] |= (*index as u64) << (x * 4);
    }
    nbt_tag_header(&mut nbt, 12, "data");
    nbt.extend_from_slice(&256i32.to_be_bytes());
    for word in words {
        nbt.extend_from_slice(&word.to_be_bytes());
    }
    nbt.extend_from_slice(&[0, 0]);
    nbt_entities_open(&mut nbt, "block_entities", entity_count);
    entities(&mut nbt);
    nbt.push(0);
    std::fs::write(
        path.join("region").join("r.0.0.mca"),
        make_single_chunk_mca(&nbt),
    )
    .unwrap();
    path
}

fn cube_blockstate(model: &str) -> Vec<u8> {
    format!(r#"{{"variants":{{"":{{"model":"{model}"}}}}}}"#).into_bytes()
}

/// Synthetic pack for the special-block tests. `missing` lists asset paths to
/// leave out (each negative case drops exactly one texture or model).
fn build_special_assets_zip(missing: &[&str]) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut zw = ZipWriter::new(&mut buf);
    let opts = SimpleFileOptions::default();
    let files: Vec<(&str, Vec<u8>)> = vec![
        (
            "assets/minecraft/models/block/cube_all.json",
            CUBE_ALL.as_bytes().to_vec(),
        ),
        (
            "assets/minecraft/blockstates/stone.json",
            cube_blockstate("minecraft:block/stone"),
        ),
        (
            "assets/minecraft/models/block/stone.json",
            cube_model("minecraft:block/stone"),
        ),
        (
            "assets/minecraft/textures/block/stone.png",
            make_solid_png(128, 128, 128, 255),
        ),
        (
            "assets/minecraft/blockstates/beacon.json",
            cube_blockstate("minecraft:block/beacon"),
        ),
        (
            "assets/minecraft/models/block/beacon.json",
            cube_model("minecraft:block/beacon"),
        ),
        (
            "assets/minecraft/textures/block/beacon.png",
            make_solid_png(120, 200, 220, 255),
        ),
        (
            "assets/minecraft/blockstates/iron_block.json",
            cube_blockstate("minecraft:block/iron_block"),
        ),
        (
            "assets/minecraft/models/block/iron_block.json",
            cube_model("minecraft:block/iron_block"),
        ),
        (
            "assets/minecraft/textures/block/iron_block.png",
            make_solid_png(220, 220, 220, 255),
        ),
        (
            "assets/minecraft/blockstates/spawner.json",
            cube_blockstate("minecraft:block/spawner"),
        ),
        (
            "assets/minecraft/models/block/spawner.json",
            cube_model("minecraft:block/spawner"),
        ),
        (
            "assets/minecraft/textures/block/spawner.png",
            make_solid_png(60, 60, 70, 255),
        ),
        (
            "assets/minecraft/blockstates/conduit.json",
            cube_blockstate("minecraft:block/conduit"),
        ),
        (
            "assets/minecraft/models/block/conduit.json",
            br#"{"textures":{"particle":"minecraft:block/conduit"}}"#.to_vec(),
        ),
        (
            "assets/minecraft/textures/block/conduit.png",
            make_solid_png(180, 140, 120, 255),
        ),
        (
            "assets/minecraft/blockstates/piston_head.json",
            br#"{"variants":{
                "facing=north,short=false,type=normal":{"model":"minecraft:block/piston_head_cube"},
                "facing=up,short=false,type=normal":{"model":"minecraft:block/piston_head_cube"},
                "facing=north,short=false,type=sticky":{"model":"minecraft:block/piston_head_cube"}
            }}"#
            .to_vec(),
        ),
        (
            "assets/minecraft/models/block/piston_head_cube.json",
            cube_model("minecraft:block/piston_side"),
        ),
        (
            "assets/minecraft/textures/block/piston_side.png",
            make_solid_png(150, 120, 100, 255),
        ),
        (
            "assets/minecraft/blockstates/player_head.json",
            cube_blockstate("minecraft:block/player_head_cube"),
        ),
        (
            "assets/minecraft/models/block/player_head_cube.json",
            cube_model("minecraft:block/stone"),
        ),
        (
            "assets/minecraft/models/item/player_head.json",
            br#"{"parent":"builtin/entity","textures":{"particle":"block/soul_sand"}}"#.to_vec(),
        ),
        (
            "assets/minecraft/models/item/diamond_sword.json",
            br#"{"parent":"minecraft:item/generated",
                "textures":{"layer0":"minecraft:item/diamond_sword"}}"#
                .to_vec(),
        ),
        (
            "assets/minecraft/models/item/generated.json",
            br#"{"parent":"builtin/generated"}"#.to_vec(),
        ),
        (
            "assets/minecraft/textures/item/diamond_sword.png",
            make_solid_png(150, 220, 230, 255),
        ),
        (
            "assets/minecraft/textures/entity/beacon_beam.png",
            make_solid_png(240, 240, 240, 200),
        ),
        (
            "assets/minecraft/textures/entity/conduit/cage.png",
            make_solid_png(200, 170, 120, 255),
        ),
        (
            "assets/minecraft/textures/entity/conduit/base.png",
            make_solid_png(190, 160, 110, 255),
        ),
        (
            "assets/minecraft/textures/entity/player/wide/steve.png",
            make_solid_png(200, 150, 100, 255),
        ),
        (
            "assets/minecraft/textures/models/armor/diamond_layer_1.png",
            make_solid_png(40, 200, 220, 255),
        ),
        (
            "assets/minecraft/textures/models/armor/diamond_layer_2.png",
            make_solid_png(30, 170, 190, 255),
        ),
        (
            "data/testmod/painting_variant/big.json",
            br#"{"asset_id":"testmod:big","width":4,"height":3}"#.to_vec(),
        ),
        (
            "assets/testmod/textures/painting/big.png",
            make_solid_png(90, 140, 200, 255),
        ),
    ];
    for (name, data) in files {
        if missing.contains(&name) {
            continue;
        }
        zw.start_file(name, opts).unwrap();
        zw.write_all(&data).unwrap();
    }
    zw.finish().unwrap();
    buf.into_inner()
}

fn beacon_world(levels: i32, with_base: bool, above: usize) -> PathBuf {
    let mut set = vec![(1, 8, 2, 8), (above, 8, 3, 8)];
    if with_base {
        for dz in 7..=9 {
            for dx in 7..=9 {
                set.push((2, dx, 1, dz));
            }
        }
    }
    write_special_world(
        "t581_beacon",
        &[
            ("minecraft:air", &[]),
            ("minecraft:beacon", &[]),
            ("minecraft:iron_block", &[]),
            ("minecraft:light_blue_stained_glass_pane", &[]),
        ],
        &set,
        1,
        |nbt| {
            nbt_tag_string(nbt, "id", "minecraft:beacon");
            for (key, value) in [("x", 8), ("y", 2), ("z", 8)] {
                nbt_tag_int(nbt, key, value);
            }
            nbt_tag_int(nbt, "levels", levels);
            nbt.push(0);
        },
    )
}

#[test]
fn beacon_beam_needs_an_active_base_and_counts_a_missing_texture() {
    let dir = beacon_world(0, true, 3);
    let assets = AssetPack::from_bytes(build_special_assets_zip(&[])).unwrap();
    let scene = load_world(&dir, Some(&assets)).unwrap();
    assert_eq!(scene.chunks[&(0, 0)].displays.len(), 1);
    let beam = &scene.chunks[&(0, 0)].displays[0];
    assert!(
        beam.bounds.max_y - beam.bounds.min_y > 60.0,
        "the beam must tower above the pyramid"
    );
    assert_eq!(scene.entity_warnings.unresolved_special_blocks, 0);

    let bare = AssetPack::from_bytes(build_special_assets_zip(&[
        "assets/minecraft/textures/entity/beacon_beam.png",
    ]))
    .unwrap();
    let scene = load_world(&dir, Some(&bare)).unwrap();
    assert_eq!(scene.chunks.get(&(0, 0)).map_or(0, |c| c.displays.len()), 0);
    assert_eq!(scene.entity_warnings.unresolved_special_blocks, 1);
    std::fs::remove_dir_all(&dir).unwrap();

    let face = &beam.model.as_ref().unwrap().elements.last().unwrap().faces[2];
    assert!(face.tint[2] > face.tint[0]);
    // A stale positive level cannot override a missing base or a solid roof.
    for (with_base, above) in [(true, 2), (false, 0)] {
        let dir = beacon_world(1, with_base, above);
        let scene = load_world(&dir, Some(&assets)).unwrap();
        assert!(scene.chunks[&(0, 0)].displays.is_empty());
        assert_eq!(scene.entity_warnings.unresolved_special_blocks, 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn conduit_shell_draws_or_counts_a_missing_texture() {
    let dir = write_special_world("t581_conduit", &[("minecraft:air", &[])], &[], 1, |nbt| {
        nbt_tag_string(nbt, "id", "minecraft:conduit");
        for (key, value) in [("x", 8), ("y", 1), ("z", 8)] {
            nbt_tag_int(nbt, key, value);
        }
        nbt.push(0);
    });
    let assets = AssetPack::from_bytes(build_special_assets_zip(&[])).unwrap();
    let scene = load_world(&dir, Some(&assets)).unwrap();
    assert_eq!(scene.chunks[&(0, 0)].displays.len(), 1);

    let bare = AssetPack::from_bytes(build_special_assets_zip(&[
        "assets/minecraft/textures/entity/conduit/cage.png",
        "assets/minecraft/textures/entity/conduit/base.png",
    ]))
    .unwrap();
    let scene = load_world(&dir, Some(&bare)).unwrap();
    // An all-air chunk with nothing baked is dropped entirely.
    assert_eq!(scene.chunks.get(&(0, 0)).map_or(0, |c| c.displays.len()), 0);
    assert_eq!(scene.entity_warnings.unresolved_special_blocks, 1);
    std::fs::remove_dir_all(dir).unwrap();
}

fn spawner_world(entity_id: &str) -> PathBuf {
    write_special_world(
        "t581_spawner",
        &[("minecraft:air", &[]), ("minecraft:spawner", &[])],
        &[(1, 8, 1, 8)],
        1,
        |nbt| {
            nbt_tag_string(nbt, "id", "minecraft:mob_spawner");
            for (key, value) in [("x", 8), ("y", 1), ("z", 8)] {
                nbt_tag_int(nbt, key, value);
            }
            nbt_tag_header(nbt, 10, "SpawnData");
            nbt_tag_header(nbt, 10, "entity");
            nbt_tag_string(nbt, "id", entity_id);
            nbt.push(0);
            nbt.push(0);
            nbt.push(0);
        },
    )
}

#[test]
fn spawner_contents_draw_when_a_model_exists_cage_only_otherwise() {
    let assets = AssetPack::from_bytes(build_special_assets_zip(&[])).unwrap();
    let dir = spawner_world("minecraft:stone");
    let scene = load_world(&dir, Some(&assets)).unwrap();
    assert_eq!(
        scene.chunks[&(0, 0)].displays.len(),
        1,
        "the stone miniature"
    );
    assert_eq!(scene.entity_warnings.unresolved_special_blocks, 0);
    std::fs::remove_dir_all(&dir).unwrap();

    let dir = spawner_world("minecraft:zombie");
    let scene = load_world(&dir, Some(&assets)).unwrap();
    assert!(scene.chunks[&(0, 0)].displays.is_empty());
    assert!(
        scene.entity_warnings.is_empty(),
        "the cage alone is visible, nothing to count"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn moving_piston_head_draws_or_counts_a_missing_model() {
    let world = || {
        write_special_world("t581_piston", &[("minecraft:air", &[])], &[], 1, |nbt| {
            nbt_tag_string(nbt, "id", "minecraft:piston");
            for (key, value) in [("x", 8), ("y", 1), ("z", 8)] {
                nbt_tag_int(nbt, key, value);
            }
            nbt_tag_int(nbt, "facing", 2);
            nbt_tag_header(nbt, 10, "blockState");
            nbt_tag_string(nbt, "Name", "minecraft:stone");
            nbt.push(0);
            nbt.push(0);
        })
    };
    let assets = AssetPack::from_bytes(build_special_assets_zip(&[])).unwrap();
    let dir = world();
    let scene = load_world(&dir, Some(&assets)).unwrap();
    let displays = &scene.chunks[&(0, 0)].displays;
    assert_eq!(displays.len(), 1, "head plus the pushed block");
    assert!(
        displays[0].model.as_ref().unwrap().elements.len() >= 2,
        "head and moved block must both be baked"
    );
    assert_eq!(scene.entity_warnings.unresolved_special_blocks, 0);
    std::fs::remove_dir_all(&dir).unwrap();

    let bare = AssetPack::from_bytes(build_special_assets_zip(&[
        "assets/minecraft/blockstates/piston_head.json",
    ]))
    .unwrap();
    let dir = world();
    let scene = load_world(&dir, Some(&bare)).unwrap();
    assert_eq!(scene.chunks.get(&(0, 0)).map_or(0, |c| c.displays.len()), 0);
    assert_eq!(scene.entity_warnings.unresolved_special_blocks, 1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn player_heads_fall_back_to_steve_with_a_warning() {
    let profile_value = STANDARD
        .encode(r#"{"textures":{"SKIN":{"url":"http://textures.minecraft.net/texture/abc"}}}"#);
    let dir = write_special_world(
        "t581_head",
        &[("minecraft:air", &[]), ("minecraft:player_head", &[])],
        &[(1, 8, 1, 8)],
        1,
        |nbt| {
            nbt_tag_string(nbt, "id", "minecraft:skull");
            for (key, value) in [("x", 8), ("y", 1), ("z", 8)] {
                nbt_tag_int(nbt, key, value);
            }
            nbt_tag_header(nbt, 10, "profile");
            nbt_tag_string(nbt, "name", "Notch");
            nbt_tag_header(nbt, 9, "properties");
            nbt.push(10);
            nbt.extend_from_slice(&1i32.to_be_bytes());
            nbt_tag_string(nbt, "name", "textures");
            nbt_tag_string(nbt, "value", &profile_value);
            nbt.push(0);
            nbt.push(0);
            nbt.push(0);
        },
    );
    let assets = AssetPack::from_bytes(build_special_assets_zip(&[])).unwrap();
    let scene = load_world(&dir, Some(&assets)).unwrap();
    assert_eq!(scene.chunks[&(0, 0)].displays.len(), 1);
    assert_eq!(scene.entity_warnings.default_player_head_skins, 1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn item_player_heads_fall_back_to_steve_with_a_warning() {
    let path =
        std::env::temp_dir().join(format!("mc_render_t581_item_head_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    write_display_entities(&path, 1, |nbt| {
        nbt_tag_string(nbt, "id", "minecraft:item_display");
        nbt_doubles(nbt, "Pos", &[6.0, 6.0, 8.0]);
        nbt_tag_header(nbt, 10, "item");
        nbt_tag_string(nbt, "id", "minecraft:player_head");
        nbt.push(0);
        nbt_tag_string(nbt, "item_display", "none");
        nbt.push(0);
    });
    let assets = AssetPack::from_bytes(build_special_assets_zip(&[])).unwrap();
    let scene = load_world(&path, Some(&assets)).unwrap();
    let displays: Vec<_> = scene
        .chunks
        .values()
        .flat_map(|c| c.displays.iter())
        .collect();
    assert_eq!(displays.len(), 1);
    assert_eq!(scene.entity_warnings.default_player_head_skins, 1);
    std::fs::remove_dir_all(path).unwrap();
}

fn armor_stand_entities(nbt: &mut Vec<u8>) {
    // Stand 1: diamond chest + leggings, sword in the main hand.
    nbt_tag_string(nbt, "id", "minecraft:armor_stand");
    nbt_doubles(nbt, "Pos", &[10.5, 1.0, 8.0]);
    nbt_tag_byte(nbt, "ShowArms", 1);
    nbt_tag_header(nbt, 9, "ArmorItems");
    nbt.push(10);
    nbt.extend_from_slice(&4i32.to_be_bytes());
    nbt.push(0);
    for id in ["minecraft:diamond_leggings", "minecraft:diamond_chestplate"] {
        nbt_tag_string(nbt, "id", id);
        nbt_tag_byte(nbt, "Count", 1);
        nbt.push(0);
    }
    nbt.push(0);
    nbt_tag_header(nbt, 9, "HandItems");
    nbt.push(10);
    nbt.extend_from_slice(&2i32.to_be_bytes());
    nbt_tag_string(nbt, "id", "minecraft:diamond_sword");
    nbt_tag_byte(nbt, "Count", 1);
    nbt.push(0);
    nbt.push(0);
    nbt_tag_header(nbt, 10, "Pose");
    nbt_doubles(nbt, "LeftArm", &[-45.0, 0.0, 0.0]);
    nbt.push(0);
    nbt.push(0);
    // Stand 2: unresolvable helmet via the 1.21 `equipment` compound.
    nbt_tag_string(nbt, "id", "minecraft:armor_stand");
    nbt_doubles(nbt, "Pos", &[13.5, 1.0, 8.0]);
    nbt_tag_header(nbt, 10, "equipment");
    nbt_tag_header(nbt, 10, "head");
    nbt_tag_string(nbt, "id", "minecraft:unobtainium_helmet");
    nbt.push(0);
    nbt.push(0);
    nbt.push(0);
}

#[test]
fn armor_stand_gear_draws_or_counts_what_it_cannot() {
    let path = std::env::temp_dir().join(format!("mc_render_t581_stand_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    let assets = AssetPack::from_bytes(build_special_assets_zip(&[])).unwrap();
    write_display_entities(&path, 2, armor_stand_entities);
    let scene = load_world(&path, Some(&assets)).unwrap();
    let stands: Vec<_> = scene
        .chunks
        .values()
        .flat_map(|c| c.displays.iter())
        .collect();
    assert_eq!(stands.len(), 2);
    let geared = &stands[0];
    assert!(
        geared.model.as_ref().unwrap().elements.len() > 10,
        "armor overlays and the hand item join the 10 wooden parts"
    );
    let armor_tex = stands
        .iter()
        .flat_map(|d| d.model.as_ref().unwrap().elements.iter())
        .flat_map(|part| part.faces.iter())
        .filter_map(|face| face.tex.as_ref())
        .any(|tex| tex.pix[0].r == 40 && tex.pix[0].g == 200);
    assert!(armor_tex, "the diamond layer texture must dress the body");
    assert_eq!(scene.entity_warnings.unresolved_armor_stand_items, 1);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn mod_painting_size_prefers_the_variant_json_over_the_texture() {
    let path = std::env::temp_dir().join(format!("mc_render_t581_painting_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    write_display_entities(&path, 1, |nbt| {
        nbt_tag_string(nbt, "id", "minecraft:painting");
        nbt_tag_byte(nbt, "facing", 0);
        nbt_tag_string(nbt, "variant", "testmod:big");
        for (name, value) in [("TileX", 8), ("TileY", 2), ("TileZ", 8)] {
            nbt_tag_int(nbt, name, value);
        }
        nbt.push(0);
    });
    // The 16x16 texture alone would guess 1x1; the variant JSON says 4x3.
    let assets = AssetPack::from_bytes(build_special_assets_zip(&[])).unwrap();
    let scene = load_world(&path, Some(&assets)).unwrap();
    let displays: Vec<_> = scene
        .chunks
        .values()
        .flat_map(|c| c.displays.iter())
        .collect();
    assert_eq!(displays.len(), 1);
    let bounds = displays[0].bounds;
    assert_eq!(bounds.max_x - bounds.min_x, 4.0);
    assert_eq!(bounds.max_y - bounds.min_y, 3.0);
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn worker_raster_reports_and_escapes_a_buried_camera() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let mut sec = TestSection::new(
        4,
        vec![
            ("minecraft:air", &[]),
            ("minecraft:stone", &[]),
            ("minecraft:barrier", &[]),
        ],
    );
    sec.set(8, 0, 8, 1);
    sec.set(8, 3, 8, 2);
    let path = write_region_zip("raster_worker", &chunk_nbt(&[sec], None));
    let shot = |id: &str, avoid: bool, y: f64| {
        serde_json::json!({"id":id,"packagePath":path,"camera":{
            "x":8.5,"y":y,"z":8.5,"yaw":0.0,"pitch":89.9,"fov":75.0,"width":320,"height":240,
            "raster":true,"avoidSolid":avoid
        }})
    };
    let lines = run_worker(
        &[
            shot("inside", false, 64.5),
            shot("above", true, 64.5),
            shot("same", false, 65.5),
            shot("barrier", false, 67.5),
        ],
        &assets,
    );
    std::fs::remove_file(path).unwrap();
    assert_eq!(lines[3]["cameraBlock"], "minecraft:barrier");
    assert_eq!(lines[0]["cameraBlock"], "minecraft:stone");
    assert_eq!(lines[1]["renderer"], "raster");
    assert_eq!(lines[1]["cameraBlock"], "minecraft:air");
    assert_eq!(lines[1]["camera"]["y"], 65.5);
    assert_eq!(
        lines[1]["adjustedFrom"],
        serde_json::json!([8.5, 64.5, 8.5])
    );
    assert_eq!(lines[1]["pngBase64"], lines[2]["pngBase64"]);
    assert_ne!(lines[0]["pngBase64"], lines[1]["pngBase64"]);
}

#[test]
fn panorama_covers_all_axes_and_wraps_behind_the_camera() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let mut sec = TestSection::new(4, vec![("minecraft:air", &[]), ("minecraft:stone", &[])]);
    // Six isolated landmarks, with sky in between. The rear one crosses the seam.
    for (x, y, z) in [
        (8, 8, 11),
        (8, 8, 5),
        (5, 8, 8),
        (11, 8, 8),
        (8, 11, 8),
        (8, 5, 8),
    ] {
        sec.set(x, y, z, 1);
    }
    let path = write_region_zip("sphere", &chunk_nbt(&[sec], None));
    let shot = |raster| serde_json::json!({"id":"sphere","packagePath":path,"camera":{"x":8.5,"y":72.5,"z":8.5,"panorama":true,"raster":raster,"width":321,"height":123,"pitch":42}});
    let mut night = shot(true);
    night["camera"]["nightVision"] = serde_json::json!(true);
    let lines = run_worker(
        &[shot(true), shot(true), night, shot(true), shot(false)],
        &assets,
    );
    assert_eq!(lines[0]["renderer"], "raster");
    assert_eq!(lines[0]["pngBase64"], lines[1]["pngBase64"]);
    assert_eq!(lines[0]["pngBase64"], lines[3]["pngBase64"]);
    std::fs::remove_file(path).unwrap();
    for line in lines {
        assert_eq!(line["projection"], "equirectangular");
        assert!(line.get("cameraBasis").is_none());
        let png = STANDARD
            .decode(line["pngBase64"].as_str().unwrap())
            .unwrap();
        let (w, h, pixels) = decode_rgb(&png);
        assert_eq!((w, h), (320, 160));
        let pixel = |x: usize, y: usize| &pixels[(y * w + x) * 3..(y * w + x) * 3 + 3];
        assert_eq!(pixel(0, 80), pixel(319, 80));
        for (x, y) in [
            (0, 80),
            (80, 80),
            (160, 80),
            (240, 80),
            (160, 0),
            (160, 159),
        ] {
            assert_ne!(pixel(x, y), pixel(120, 80), "missing landmark at {x},{y}");
        }
    }
}

#[test]
fn webp_delivery_preserves_panorama_dimensions_and_png_opt_in() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let path = write_region_zip("webp", &chunk_nbt(&[], None));
    let req = |format| serde_json::json!({"id":"format","packagePath":path,"camera":{"x":0,"y":70,"z":0,"panorama":true,"width":320,"format":format}});
    let lines = run_worker(&[req("webp"), req("png")], &assets);
    std::fs::remove_file(path).unwrap();
    let webp = STANDARD
        .decode(lines[0]["webpBase64"].as_str().unwrap())
        .unwrap();
    let decoded = webp::Decoder::new(&webp).decode().unwrap();
    assert_eq!((decoded.width(), decoded.height()), (320, 160));
    assert!(lines[0].get("pngBase64").is_none());
    assert!(lines[1].get("webpBase64").is_none());
    assert!(
        STANDARD
            .decode(lines[1]["pngBase64"].as_str().unwrap())
            .unwrap()
            .starts_with(b"\x89PNG")
    );
}

#[test]
fn webp_preview_is_sent_only_when_asked_or_frame_is_too_large() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let path = write_region_zip("preview", &chunk_nbt(&[], None));
    let req = |preview: serde_json::Value| serde_json::json!({"id":"preview","packagePath":path,"camera":{"x":0,"y":70,"z":0,"panorama":true,"width":320,"format":"webp","preview":preview}});
    let lines = run_worker(
        &[
            req(serde_json::json!({"width":160,"maxBytes":1_000_000,"always":true})),
            req(serde_json::json!({"width":160,"maxBytes":1_000_000})),
            req(serde_json::json!({"width":200,"maxBytes":1})),
        ],
        &assets,
    );
    std::fs::remove_file(path).unwrap();
    let preview = STANDARD
        .decode(lines[0]["preview"]["webpBase64"].as_str().unwrap())
        .unwrap();
    let decoded = webp::Decoder::new(&preview).decode().unwrap();
    assert_eq!((decoded.width(), decoded.height()), (160, 80));
    assert_eq!(lines[0]["preview"]["width"], 160);
    // A small frame needs no preview; one that cannot fit any width gets none.
    assert!(lines[1].get("preview").is_none());
    assert!(lines[2].get("preview").is_none());
    assert!(lines[2]["webpBase64"].as_str().is_some());
}

fn write_one_chunk_package(path: &std::path::Path, block: &str) {
    let mca = integrity_chunk(3955, &[(&[block], None)]);
    let mut writer = ZipWriter::new(std::fs::File::create(path).unwrap());
    writer
        .start_file("world/region/r.0.0.mca", SimpleFileOptions::default())
        .unwrap();
    writer.write_all(&mca).unwrap();
    writer.finish().unwrap();
}

fn worker_replies(input: &[serde_json::Value], assets: &AssetPack) -> Vec<serde_json::Value> {
    let text: String = input.iter().map(|v| format!("{v}\n")).collect();
    let mut out = Vec::new();
    run_stdio_loop(Cursor::new(text.as_bytes()), &mut out, Some(assets)).unwrap();
    String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// A new package of the same mapId reloads only its changed chunks, and the
/// frame matches a fresh full load of that package pixel for pixel.
#[test]
fn incremental_reload_matches_full_load() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let dir = std::env::temp_dir().join(format!("mc_render_incr_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (a, b) = (dir.join("a.zip"), dir.join("b.zip"));
    write_one_chunk_package(&a, "minecraft:stone");
    write_one_chunk_package(&b, "minecraft:glass");
    let shot = |id: &str, path: &std::path::Path| {
        serde_json::json!({
            "id": id, "packagePath": path.to_string_lossy(), "mapId": "incr",
            "camera": {"x": 8.0, "y": 30.0, "z": -12.0, "yaw": 0.0, "pitch": 40.0, "fov": 70.0,
                       "width": 96, "height": 64, "raster": true}
        })
    };
    let warm = worker_replies(&[shot("a", &a), shot("b", &b)], &assets);
    assert_eq!(warm[0]["timings"]["scene"], "full");
    assert_eq!(
        warm[1]["timings"]["scene"], "incremental",
        "{}",
        warm[1]["timings"]
    );
    assert_eq!(warm[1]["timings"]["changedChunks"], 1);
    let cold = worker_replies(&[shot("b", &b)], &assets);
    assert_eq!(cold[0]["timings"]["scene"], "full");
    assert_eq!(
        warm[1]["pngBase64"], cold[0]["pngBase64"],
        "incremental frame differs from a full load"
    );
    assert_ne!(
        warm[0]["pngBase64"], warm[1]["pngBase64"],
        "the edit is not visible"
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// One-block-type chunk NBT without position tags, for any region slot.
fn uniform_chunk_nbt(block: &str) -> Vec<u8> {
    let mut nbt = Vec::new();
    nbt_tag_header(&mut nbt, 10, "");
    nbt_tag_int(&mut nbt, "DataVersion", 3955);
    nbt_tag_header(&mut nbt, 9, "sections");
    nbt.push(10);
    nbt.extend_from_slice(&1i32.to_be_bytes());
    nbt_tag_byte(&mut nbt, "Y", 0);
    nbt_tag_header(&mut nbt, 10, "block_states");
    nbt_tag_header(&mut nbt, 9, "palette");
    nbt.push(10);
    nbt.extend_from_slice(&1i32.to_be_bytes());
    nbt_tag_string(&mut nbt, "Name", block);
    nbt.push(0);
    nbt.extend_from_slice(&[0, 0]);
    nbt.push(0);
    nbt
}

/// A region file holding `chunks` as `(slot, nbt)`, slot = x + 32 * z.
fn multi_chunk_mca(chunks: &[(usize, Vec<u8>)]) -> Vec<u8> {
    let mut mca = vec![0u8; 8192];
    for (slot, nbt) in chunks {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(nbt).unwrap();
        let compressed = enc.finish().unwrap();
        let sector = mca.len() / 4096;
        let sectors = (5 + compressed.len()).div_ceil(4096);
        mca[slot * 4..slot * 4 + 4].copy_from_slice(&[
            (sector >> 16) as u8,
            (sector >> 8) as u8,
            sector as u8,
            sectors as u8,
        ]);
        let mut payload = ((compressed.len() + 1) as u32).to_be_bytes().to_vec();
        payload.push(2);
        payload.extend_from_slice(&compressed);
        payload.resize(sectors * 4096, 0);
        mca.extend_from_slice(&payload);
    }
    mca
}

/// A frame loads only the chunks within its render distance; a camera far
/// away reads its own chunks into the same scene, and that frame matches a
/// fresh load at the far camera pixel for pixel.
#[test]
fn lazy_load_reads_chunks_near_the_camera_and_extends_in_place() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let path = std::env::temp_dir().join(format!("mc_render_lazy_{}.zip", std::process::id()));
    let mut writer = ZipWriter::new(std::fs::File::create(&path).unwrap());
    writer
        .start_file("world/region/r.0.0.mca", SimpleFileOptions::default())
        .unwrap();
    let stone = uniform_chunk_nbt("minecraft:stone");
    writer
        .write_all(&multi_chunk_mca(&[(0, stone.clone()), (1, stone.clone())]))
        .unwrap();
    writer
        .start_file("world/region/r.1.0.mca", SimpleFileOptions::default())
        .unwrap();
    // Chunk (40, 0): 640 blocks east, beyond the 12-chunk render distance.
    writer
        .write_all(&multi_chunk_mca(&[(
            8,
            uniform_chunk_nbt("minecraft:glass"),
        )]))
        .unwrap();
    writer.finish().unwrap();
    let shot = |id: &str, x: f64| {
        serde_json::json!({
            "id": id, "packagePath": path.to_string_lossy(), "mapId": "lazy",
            "camera": {"x": x, "y": 30.0, "z": -12.0, "yaw": 0.0, "pitch": 40.0, "fov": 70.0,
                       "width": 96, "height": 64, "raster": true}
        })
    };
    let warm = worker_replies(
        &[
            shot("near", 8.0),
            shot("near-again", 12.0),
            shot("far", 648.0),
        ],
        &assets,
    );
    assert_eq!(warm[0]["timings"]["scene"], "full", "{}", warm[0]);
    assert_eq!(warm[1]["timings"]["scene"], "hit", "{}", warm[1]["timings"]);
    assert_eq!(
        warm[2]["timings"]["scene"], "extended",
        "{}",
        warm[2]["timings"]
    );
    assert_eq!(warm[2]["timings"]["changedChunks"], 1);
    let cold = worker_replies(&[shot("far", 648.0)], &assets);
    assert_eq!(cold[0]["timings"]["scene"], "full");
    assert_eq!(
        warm[2]["pngBase64"], cold[0]["pngBase64"],
        "extended frame differs from a fresh load"
    );
    assert_ne!(warm[0]["pngBase64"], warm[2]["pngBase64"]);
    let _ = std::fs::remove_file(path);
}

#[test]
fn a_shot_past_its_deadline_is_partial_and_the_next_one_completes_it() {
    let assets = AssetPack::from_bytes(build_test_assets_zip()).unwrap();
    let path = std::env::temp_dir().join(format!("mc_render_deadline_{}.zip", std::process::id()));
    let mut writer = ZipWriter::new(std::fs::File::create(&path).unwrap());
    writer
        .start_file("world/region/r.0.0.mca", SimpleFileOptions::default())
        .unwrap();
    let stone = uniform_chunk_nbt("minecraft:stone");
    let chunks: Vec<(usize, Vec<u8>)> = (0..12)
        .flat_map(|cx| (0..4).map(move |cz| cz * 32 + cx))
        .map(|slot| (slot, stone.clone()))
        .collect();
    writer.write_all(&multi_chunk_mca(&chunks)).unwrap();
    writer.finish().unwrap();
    let shot = |id: &str, deadline: Option<u64>| {
        let mut req = serde_json::json!({
            "id": id, "packagePath": path.to_string_lossy(), "mapId": "deadline",
            "camera": {"x": 8.0, "y": 30.0, "z": 8.0, "yaw": -90.0, "pitch": 15.0, "fov": 70.0,
                       "width": 96, "height": 64, "raster": true}
        });
        if let Some(ms) = deadline {
            req["deadlineMs"] = ms.into();
        }
        req
    };
    let warm = worker_replies(&[shot("rushed", Some(1)), shot("calm", None)], &assets);
    assert_eq!(warm[0]["ok"], true, "{}", warm[0]);
    assert_eq!(
        warm[0]["timings"]["partial"], true,
        "{}",
        warm[0]["timings"]
    );
    assert_eq!(warm[0]["timings"]["deferredChunks"], true);
    assert!(
        warm[1]["timings"].get("partial").is_none(),
        "{}",
        warm[1]["timings"]
    );
    assert_eq!(warm[1]["timings"]["scene"], "extended");
    let cold = worker_replies(&[shot("calm", None)], &assets);
    assert_eq!(
        warm[1]["pngBase64"], cold[0]["pngBase64"],
        "completed frame differs from a full load"
    );
    let _ = std::fs::remove_file(path);
}
