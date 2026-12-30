use std::f64::consts::FRAC_PI_2;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use mc_render::assets::decode_png;
use mc_render::bedrock::BedrockModel;
use mc_render::person::{People, PersonScene};
use mc_render::player::{PlayerPose, Wearable};
use mc_render::preview::encode_rgb_png;
use serde_json::{Value, json};

const TILE: usize = 96;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mc_render_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> String {
        std::fs::write(self.0.join(name), bytes).unwrap();
        self.file(name)
    }

    fn file(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }

    fn gun(&self) -> [String; 2] {
        let geo = json!({
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {
                    "identifier": "geometry.gun", "texture_width": 16, "texture_height": 16
                },
                "bones": [
                    {"name": "gun", "pivot": [0, 0, 0],
                     "cubes": [{"origin": [-1, -1, -20], "size": [2, 2, 20], "uv": [0, 0]}]},
                    {"name": "additional_magazine", "parent": "gun", "pivot": [0, 0, -20],
                     "cubes": [{"origin": [-1, -1, -24], "size": [2, 2, 4], "uv": [0, 0]}]},
                    {"name": "thirdperson_hand", "pivot": [0, 0, 0]}
                ]
            }]
        });
        let pixels = [40, 220, 60].repeat(16 * 16);
        [
            self.write("gun.geo.json", geo.to_string().as_bytes()),
            self.write("gun.png", &encode_rgb_png(16, 16, &pixels).unwrap()),
        ]
    }

    fn clips(&self) -> String {
        let clips = json!({"animations": {
            "hold_upper": {"loop": true, "animation_length": 1.0, "bones": {
                "rightArm": {"rotation": [-90, 0, 0]}
            }},
            "reload_upper": {"animation_length": 2.0, "bones": {
                "rightArm": {"rotation": [-40, 0, 0]}
            }}
        }});
        self.write("clips.json", clips.to_string().as_bytes())
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mc-render"))
        .args(args)
        .output()
        .unwrap()
}

fn weapon(folder: &Folder, extra: &[&str]) -> Output {
    let [geo, texture] = folder.gun();
    let mut args = vec![
        "preview-weapon",
        "--geo",
        &geo,
        "--texture",
        &texture,
        "--width",
        "96",
        "--height",
        "96",
    ];
    args.extend(extra);
    run(&args)
}

fn pixels(path: impl AsRef<Path>) -> Vec<u8> {
    let decoder = png::Decoder::new(std::io::Cursor::new(std::fs::read(path).unwrap()));
    let mut reader = decoder.read_info().unwrap();
    let mut out = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut out).unwrap();
    out.truncate(info.buffer_size());
    out
}

fn frame(arm_turn: f64, bend: f64) -> Value {
    json!({
        "body": [0, 0, 0, 0, 0, 0],
        "parts": [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [-5, 2, 0, arm_turn, 0, 0, bend],
            [5, 2, 0, 0, 0, 0, 0],
            [-1.9, 12, 0, 0, 0, 0, 0],
            [1.9, 12, 0, 0, 0, 0, 0]
        ]
    })
}

fn scene(tiles: Value) -> Value {
    json!({
        "tiles": tiles, "view": [0, 0], "width": TILE, "height": TILE, "columns": 2,
        "background": "transparent"
    })
}

fn drawn(folder: &Folder, scene: &Value) -> Vec<u8> {
    let out = folder.0.join("people.png");
    let scene = PersonScene::parse(scene.to_string().as_bytes()).unwrap();
    People::load(&scene, None)
        .unwrap()
        .write_image(&out)
        .unwrap();
    pixels(out)
}

fn covered(sheet: &[u8], columns: usize, tile: usize) -> Vec<(usize, usize)> {
    let border = if columns == 1 { 0 } else { 2 };
    let width = columns * (TILE + border) + border;
    let left = border + tile * (TILE + border);
    (0..TILE * TILE)
        .map(|i| (i % TILE, i / TILE))
        .filter(|(x, y)| sheet[((border + y) * width + left + x) * 4 + 3] > 127)
        .collect()
}

#[test]
fn a_held_gun_shows_what_it_wears() {
    let folder = Folder::new("worn");
    let [geo, texture] = folder.gun();
    let seen = |attachments: Value| {
        let gun = json!({"geo": geo, "texture": texture, "scale": 1, "attachments": attachments});
        let tile = json!({"held": {"gun": gun}, "frames": [frame(-1.57, 0.0)]});
        let mut scene = scene(json!([tile]));
        scene.as_object_mut().unwrap().remove("view");
        scene["camera"] = json!({"eye": [-3, 1.4, -0.5], "yaw": -90, "pitch": 0, "fov": 60});
        covered(&drawn(&folder, &scene), 1, 0).len()
    };
    let worn = format!("thirdperson_hand={geo}:{texture}:scale=3");
    assert!(seen(json!([worn])) > seen(json!([])) + 50);
}

#[test]
fn a_folded_elbow_leaves_the_hand_in_place_in_one_piece() {
    let folder = Folder::new("elbow");
    let sleeve = json!({
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.sleeve", "texture_width": 64, "texture_height": 64
            },
            "bones": [{"name": "armorRightArm", "pivot": [-5, 22, 0],
                "cubes": [{"origin": [-8, 12, -2], "size": [4, 12, 4], "uv": [0, 0]}]},
                {"name": "armorRightLeg", "pivot": [-1.9, 12, 0]},
                {"name": "rightShin", "parent": "armorRightLeg", "pivot": [-1.9, 6, 0]}]
        }]
    });
    let worn = json!([[
        folder.write("sleeve.geo.json", sleeve.to_string().as_bytes()),
        folder.write(
            "sleeve.png",
            &encode_rgb_png(64, 64, &[200; 64 * 64 * 3]).unwrap()
        )
    ]]);
    let arm = |bend: f64| {
        let mut scene = scene(json!([
            {"wearables": worn, "frames": [frame(-1.57, bend)]}
        ]));
        scene.as_object_mut().unwrap().remove("view");
        scene["camera"] = json!({"eye": [-5, 0.9, 0], "yaw": -90, "pitch": 0, "fov": 30});
        let shown = covered(&drawn(&folder, &scene), 1, 0);
        let columns: std::collections::BTreeSet<_> = shown.iter().map(|(x, _)| *x).collect();
        let (first, last) = (columns.first().unwrap(), columns.last().unwrap());
        assert_eq!(columns.len(), last - first + 1, "a gap in the arm");
        let rows: std::collections::BTreeSet<_> = shown
            .iter()
            .filter(|(x, _)| (TILE / 2 - 15..TILE / 2 - 10).contains(x))
            .map(|(_, y)| *y)
            .collect();
        (TILE / 2 - first, rows.len())
    };
    let ((reach, thickness), (folded_reach, folded_thickness)) = (arm(0.0), arm(2.0));
    assert!(
        folded_reach.abs_diff(reach) <= 4,
        "{reach} -> {folded_reach}"
    );
    assert!(
        folded_thickness > thickness + 4,
        "{thickness} -> {folded_thickness}"
    );
}

#[test]
fn outside_views_show_the_person_who_holds_the_gun() {
    let folder = Folder::new("outside_views");
    let clips = folder.clips();
    let picture = |view: &str, person: bool| {
        let out = folder.file("view.png");
        let mut args = vec!["--view", view, "--transparent", "--out", &out];
        if person {
            args.extend(["--player-anim", &clips, "--player-clip", "hold_upper"]);
        }
        let ran = weapon(&folder, &args);
        assert!(
            ran.status.success(),
            "{}",
            String::from_utf8_lossy(&ran.stderr)
        );
        let shown = pixels(&out);
        let gun = |px: &&[u8]| px[3] > 127 && px[1] > 90 && px[0] < 90 && px[2] < 110;
        let all = shown.chunks(4).filter(|px| px[3] > 127).count();
        (all, shown.chunks(4).filter(gun).count())
    };
    for view in ["left", "right", "front", "back", "30,10"] {
        let (all, gun) = picture(view, true);
        assert!(all > 3 * gun.max(100), "{view}: {all} pixels, {gun} of gun");
    }
    let (all, gun) = picture("left", false);
    assert!(gun * 10 > all * 9, "{all} pixels, {gun} of gun");
}

#[test]
fn only_the_turntable_moves_the_camera() {
    let folder = Folder::new("still_camera");
    let frames = |extra: &[&str]| {
        let out = folder.file("frames.raw");
        let mut args = vec!["--view", "left", "--fps", "8", "--out", &out];
        args.extend(extra);
        assert!(weapon(&folder, &args).status.success());
        let raw = std::fs::read(&out).unwrap();
        raw.chunks(TILE * TILE * 3)
            .map(<[u8]>::to_vec)
            .collect::<Vec<_>>()
    };
    let still = frames(&["--duration", "1"]);
    assert_eq!(still.len(), 8);
    assert!(still.iter().all(|frame| *frame == still[0]));
    let turning = frames(&["--turntable", "1"]);
    assert_eq!(turning.len(), 8);
    assert!(turning[2] != turning[0]);
}

#[test]
fn a_tilted_cube_of_the_sleeve_keeps_its_shape_at_a_folded_elbow() {
    let cube = |tilt: f64| {
        json!({"origin": [-7, 14, 2], "size": [2, 6, 1], "uv": [0, 0],
               "pivot": [-6, 17, 2.5], "rotation": [tilt, 0, 0]})
    };
    let edges = |tilt: f64| {
        let sleeve = json!({"minecraft:geometry": [{
            "description": {
                "identifier": "geometry.sleeve", "texture_width": 16, "texture_height": 16
            },
            "bones": [
                {"name": "armorRightArm", "pivot": [-5, 22, 0], "cubes": [cube(tilt)]},
                {"name": "armorRightLeg", "pivot": [-1.9, 12, 0]},
                {"name": "rightShin", "parent": "armorRightLeg", "pivot": [-1.9, 6, 0]}
            ]
        }]});
        let model = BedrockModel::parse(sleeve.to_string().as_bytes(), None).unwrap();
        let texture = decode_png(&encode_rgb_png(16, 16, &[200; 16 * 16 * 3]).unwrap()).unwrap();
        let worn = Wearable::new(model, Arc::new(texture));
        let mut pose = PlayerPose::default();
        pose.bends.right_arm = -1.2;
        let mut lengths: Vec<i64> = worn
            .posed_quads(&pose)
            .iter()
            .flat_map(|(quads, _)| quads.iter())
            .flat_map(|quad| (0..4).map(|i| (quad.verts[i], quad.verts[(i + 1) % 4])))
            .map(|(a, b)| {
                let length: f32 = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum();
                (f64::from(length.sqrt()) * 1600.0).round() as i64
            })
            .collect();
        lengths.sort_unstable();
        lengths.dedup();
        lengths
    };
    assert_eq!(edges(20.0), [100, 200, 600]);
    assert_ne!(
        edges(0.0),
        [100, 200, 600],
        "a cube along the arm is cut at the elbow"
    );
}

#[test]
fn unknown_names_are_answered_with_the_known_ones() {
    let folder = Folder::new("unknown_names");
    let (clips, out) = (folder.clips(), folder.file("never.png"));
    let refused = |extra: &[&str]| {
        let ran = weapon(&folder, &[extra, &["--out", &out]].concat());
        assert!(!ran.status.success());
        assert!(!Path::new(&out).exists());
        String::from_utf8_lossy(&ran.stderr).into_owned()
    };
    let clip = refused(&["--player-anim", &clips, "--player-clip", "relaod_upper"]);
    assert!(
        clip.contains("hold_upper") && clip.contains("reload_upper"),
        "{clip}"
    );
    let view = refused(&["--view", "lft"]);
    assert!(view.contains("left") && view.contains("front"), "{view}");
}

#[test]
fn a_group_is_drawn_to_one_scale_and_an_empty_tile_stays_empty() {
    let folder = Folder::new("people");
    let [geo, texture] = folder.gun();
    let held = json!({"gun": {"geo": geo, "texture": texture, "scale": 1.0}});
    let sheet = drawn(
        &folder,
        &scene(json!([
            {"held": held, "frames": [frame(-1.6, 0.0)]},
            {"frames": [frame(-1.6, 0.0)]}
        ])),
    );
    let with_gun = covered(&sheet, 2, 0);
    let without = covered(&sheet, 2, 1);
    assert!(with_gun.len() > without.len());
    let shown_twice = without.iter().filter(|at| with_gun.contains(at)).count();
    assert_eq!(shown_twice, without.len());

    let sheet = drawn(
        &folder,
        &scene(json!([{"frames": [frame(0.0, 0.0)]}, {"frames": []}])),
    );
    assert!(covered(&sheet, 2, 1).is_empty());
}

#[test]
fn a_caption_does_not_cover_the_head() {
    let folder = Folder::new("caption");
    let top = |label: &str| {
        let tile = json!({"label": label, "frames": [frame(0.0, 0.0)]});
        let sheet = drawn(
            &folder,
            &scene(json!([tile, {"label": label, "frames": []}])),
        );
        let caption = covered(&sheet, 2, 1);
        let person = covered(&sheet, 2, 0).into_iter();
        person
            .filter(|at| !caption.contains(at))
            .map(|(_, y)| y)
            .min()
            .unwrap()
    };
    assert!(top("") < 8, "{}", top(""));
    assert!(top("hold") >= 22, "{}", top("hold"));
}

#[test]
fn a_still_camera_shows_the_player_from_its_side() {
    let folder = Folder::new("still_person");
    let from = |eye: [f64; 3], yaw: f64| {
        let mut scene = scene(json!([{"frames": [frame(-1.57, 0.0)]}]));
        scene.as_object_mut().unwrap().remove("view");
        scene["camera"] = json!({"eye": eye, "yaw": yaw, "pitch": 0, "fov": 40});
        let shown = covered(&drawn(&folder, &scene), 1, 0);
        let count = |side: fn(usize) -> bool| shown.iter().filter(|(x, _)| side(*x)).count();
        count(|x| x < TILE / 2) as f64 / count(|x| x >= TILE / 2) as f64
    };
    assert!(
        from([-5.0, 0.9, 0.0], -90.0) > 1.15,
        "the arm points to the left"
    );
    assert!(
        from([5.0, 0.9, 0.0], 90.0) < 0.87,
        "the arm points to the right"
    );
}

#[test]
fn a_slim_hand_holds_the_gun_half_a_pixel_closer_to_the_body() {
    let folder = Folder::new("slim_person");
    let [geo, texture] = folder.gun();
    let mut scene = scene(json!([{
        "held": {"gun": {"geo": geo, "texture": texture, "scale": 1}},
        "frames": [frame(-1.57, 0.0)]
    }]));
    scene["width"] = json!(960);
    scene.as_object_mut().unwrap().remove("view");
    scene["camera"] = json!({"eye": [0, 1.4, -40], "yaw": 0, "pitch": 0, "fov": 3});
    let mut middle_of_gun = |slim: bool| {
        scene["tiles"][0]["slim"] = json!(slim);
        let row: Vec<usize> = drawn(&folder, &scene)
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, pixel)| pixel[1] > 90 && pixel[0] < pixel[1] / 2)
            .map(|(i, _)| i % 960)
            .collect();
        row.iter().sum::<usize>() as f64 / row.len() as f64
    };
    let pixel_of_model = 0.9375 / 16.0 * TILE as f64 / (2.0 * 40.0 * 1.5f64.to_radians().tan());
    let moved = (middle_of_gun(false) - middle_of_gun(true)).abs() / pixel_of_model;
    assert!((moved - 0.5).abs() < 0.1, "{moved}");
}

#[test]
fn a_clip_moves_the_bones_of_the_gun_and_the_round_in_the_left_hand() {
    let folder = Folder::new("gun_parts");
    let [geo, texture] = folder.gun();
    let mut scene = scene(json!([{
        "held": {"gun": {"geo": geo, "texture": texture, "scale": 1}},
        "frames": [frame(-FRAC_PI_2, 0.0)]
    }]));
    scene["width"] = json!(960);
    scene["height"] = json!(960);
    scene.as_object_mut().unwrap().remove("view");
    scene["camera"] = json!({"eye": [-40, 0.9, 0], "yaw": -90, "pitch": 0, "fov": 8});
    let pixel_of_model = 0.9375 / 16.0 * 960.0 / (2.0 * 40.0 * 4f64.to_radians().tan());
    let mut middle_of_round = |gun_part: Option<[f64; 6]>, left_hand: Option<[f64; 6]>| {
        let bone = |at| json!({"bone": "additional_magazine", "at": at});
        let mut parts = vec![json!({"bone": "gun", "at": [0, 0, 0, 0, 0, 0], "shown": false})];
        parts.extend(gun_part.map(bone));
        scene["tiles"][0]["frames"][0]["gun_parts"] = json!(parts);
        scene["tiles"][0]["frames"][0]["left_hand"] = json!(left_hand.map(bone));
        let shown: Vec<[f64; 2]> = drawn(&folder, &scene)
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, pixel)| pixel[1] > 60 && pixel[2] < pixel[1] / 2)
            .map(|(i, _)| [i % 960, i / 960].map(|at| at as f64 / pixel_of_model))
            .collect();
        let sum = shown
            .iter()
            .fold([0.0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
        sum.map(|total| total / shown.len() as f64)
    };
    let mut moved = |from: [Option<[f64; 6]>; 2], to: [Option<[f64; 6]>; 2]| {
        let (from, to) = (
            middle_of_round(from[0], from[1]),
            middle_of_round(to[0], to[1]),
        );
        [to[0] - from[0], to[1] - from[1]]
    };
    let close = |[x, y]: [f64; 2], wanted: [f64; 2]| {
        assert!(
            (x - wanted[0]).abs() < 0.15 && (y - wanted[1]).abs() < 0.15,
            "{x} {y}, not {wanted:?}"
        );
    };
    let still = Some([0.0; 6]);
    let ahead = Some([0.0, 0.0, -6.0, 0.0, 0.0, 0.0]);
    let nose_up = Some([0.0, 0.0, 0.0, -FRAC_PI_2, 0.0, 0.0]);
    close(moved([still, None], [ahead, None]), [-6.0, 0.0]);
    close(moved([still, None], [nose_up, None]), [2.0, -2.0]);

    let beside_the_elbow = Some([6.0, 9.0, 0.0, 0.0, 0.0, 0.0]);
    let beside_the_hand = Some([6.0, 13.0, 0.0, 0.0, 0.0, 0.0]);
    close(
        moved([None, beside_the_elbow], [None, beside_the_hand]),
        [0.0, 4.0],
    );
}

#[test]
fn an_empty_gun_has_no_round_in_it() {
    let folder = Folder::new("empty_gun");
    let [geo, texture] = folder.gun();
    let with_round = std::fs::read_to_string(geo).unwrap();
    let geo = folder.write(
        "loaded.geo.json",
        with_round
            .replace("additional_magazine", "bullet_in_mag")
            .as_bytes(),
    );
    let mut scene = scene(json!([{
        "held": {"gun": {"geo": geo, "texture": texture, "scale": 1}},
        "frames": [frame(-FRAC_PI_2, 0.0)]
    }]));
    scene.as_object_mut().unwrap().remove("view");
    scene["camera"] = json!({"eye": [-5, 0.9, 0], "yaw": -90, "pitch": 0, "fov": 60});
    let mut length = |loaded: bool| {
        scene["tiles"][0]["frames"][0]["loaded"] = json!(loaded);
        let shown = covered(&drawn(&folder, &scene), 1, 0);
        shown.iter().map(|(x, _)| TILE - x).max()
    };
    assert!(length(true) > length(false));
}

#[test]
fn an_unsmoothed_picture_takes_the_centre_of_every_pixel() {
    let folder = Folder::new("unsmoothed_person");
    let mut scene = scene(json!([{"frames": [frame(0.4, 0.0)]}]));
    scene["background"] = json!("transparent");
    let mut half_covered = |smooth: bool| {
        scene["smooth"] = json!(smooth);
        drawn(&folder, &scene)
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| !matches!(pixel[3], 0 | 255))
            .count()
    };
    assert!(half_covered(true) > 0);
    assert_eq!(half_covered(false), 0);
}

#[test]
fn a_scene_that_cannot_be_drawn_is_explained() {
    let refused = |scene: Value| PersonScene::parse(scene.to_string().as_bytes()).unwrap_err();
    assert!(refused(scene(json!([{"frames": []}]))).contains("frame"));
    let mut two_cameras = scene(json!([{"frames": [frame(0.0, 0.0)]}]));
    two_cameras["camera"] = json!({"eye": [0, 0, 0], "yaw": 0, "pitch": 0, "fov": 40});
    assert!(refused(two_cameras).contains("either"));
    let mut misspelt = scene(json!([{"frames": [frame(0.0, 0.0)]}]));
    misspelt["heigth"] = json!(3);
    assert!(refused(misspelt).contains("heigth"));
}
