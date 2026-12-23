use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use mc_render::person::{People, PersonScene};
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
