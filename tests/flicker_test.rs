use std::path::PathBuf;
use std::process::Command;

use mc_render::flicker::{FlickerReport, LookFlicker};
use mc_render::person::{People, PersonScene};
use mc_render::preview::encode_rgb_png;
use serde_json::{Value, json};

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mc_render_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str, bytes: &[u8]) -> String {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path.to_str().unwrap().to_owned()
    }

    /// A box in front of the body whose face towards the viewer is `gap` pixels nearer.
    fn plate(&self, name: &str, color: [u8; 3], [x, y, wide, high]: [f64; 4], gap: f64) -> Value {
        let geo = json!({
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {
                    "identifier": "geometry.plate", "texture_width": 16, "texture_height": 16
                },
                "bones": [{"name": "body", "pivot": [0, 24, 0], "cubes": [{
                    "origin": [x, y, -12.0 - gap], "size": [wide, high, 4], "uv": [0, 0]
                }]}]
            }]
        });
        json!([
            self.file(&format!("{name}.geo.json"), geo.to_string().as_bytes()),
            self.file(
                &format!("{name}.png"),
                &encode_rgb_png(16, 16, &color.repeat(16 * 16)).unwrap()
            )
        ])
    }

    /// A green plate `gap` pixels in front of a wider red one, drawn before or after it.
    fn plates(&self, gap: f64, front_is_drawn_last: bool) -> Value {
        let red = self.plate("red", [255, 0, 0], [-10.0, 8.0, 20.0, 16.0], 0.0);
        let green = self.plate("green", [0, 255, 0], [-6.3, 10.1, 11.7, 11.3], gap);
        let worn = if front_is_drawn_last {
            json!([red, green])
        } else {
            json!([green, red])
        };
        json!({
            "tiles": [{"wearables": worn, "frames": [{
                "body": [0, 0, 0, 0, 0, 0],
                "parts": [
                    [0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0],
                    [-5, 2, 0, 0, 0, 0, 0],
                    [5, 2, 0, 0, 0, 0, 0],
                    [-1.9, 12, 0, 0, 0, 0, 0],
                    [1.9, 12, 0, 0, 0, 0, 0]
                ]
            }]}],
            "view": [17, 0], "width": 128, "height": 128
        })
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn people(scene: &Value) -> People {
    People::load(
        &PersonScene::parse(scene.to_string().as_bytes()).unwrap(),
        None,
    )
    .unwrap()
}

fn check(scene: &Value) -> FlickerReport {
    let mut scene = scene.clone();
    scene["game_depth"] = json!({});
    people(&scene).check_flicker().unwrap()
}

fn look(report: &FlickerReport, distance: f64, zoom: f64) -> &LookFlicker {
    let mut looks = report.looks.iter();
    looks
        .find(|look| look.distance == distance && look.zoom == zoom)
        .unwrap()
}

fn picture(folder: &Folder, scene: &Value) -> Vec<u8> {
    let out = folder.0.join("picture.png");
    people(scene).write_image(&out).unwrap();
    let decoder = png::Decoder::new(std::io::Cursor::new(std::fs::read(out).unwrap()));
    let mut reader = decoder.read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size()];
    reader.next_frame(&mut pixels).unwrap();
    pixels
}

#[test]
fn faces_in_one_plane_flicker_at_every_distance() {
    let folder = Folder::new("flicker_zero");
    for front_is_drawn_last in [false, true] {
        let report = check(&folder.plates(0.0, front_is_drawn_last));
        assert_eq!(report.looks.len(), 6);
        for look in &report.looks {
            assert!(look.share > 0.01, "{look:?}");
            let pair = &look.pairs[0];
            assert_eq!([&pair.shown, &pair.hidden], ["body#0", "body#0"]);
        }
        assert!(report.eye > 100.0 && report.scope > 100.0);
    }
}

#[test]
fn a_small_gap_flickers_only_from_afar_and_a_wide_one_never() {
    let folder = Folder::new("flicker_gap");
    let small = check(&folder.plates(0.02, false));
    assert_eq!(look(&small, 4.0, 1.0).flicker, 0.0);
    assert!(look(&small, 80.0, 8.0).flicker > 100.0);
    let wide = check(&folder.plates(0.4, false));
    for look in &wide.looks {
        assert!(look.share < 0.0005, "{look:?}");
    }
}

#[test]
fn a_check_repeats_to_the_last_digit() {
    let folder = Folder::new("flicker_repeat");
    let scene = folder.plates(0.02, false);
    assert_eq!(check(&scene).json(), check(&scene).json());
}

#[test]
fn a_picture_shows_the_hidden_plate_only_with_game_depth() {
    let folder = Folder::new("flicker_picture");
    let mut scene = folder.plates(0.02, false);
    scene.as_object_mut().unwrap().remove("view");
    scene["camera"] = json!({"eye": [0, 1.0, -80], "yaw": 0, "pitch": 0, "fov": 1});
    let green = |scene: &Value| {
        let pixels = picture(&folder, scene);
        pixels
            .chunks(3)
            .filter(|px| px[1] > 80 && px[0] < 30)
            .count()
    };
    let exact = green(&scene);
    scene["game_depth"] = json!({});
    let rounded = green(&scene);
    assert!(rounded * 10 < exact * 9, "{exact} -> {rounded}");
}

#[test]
fn a_picture_without_game_depth_is_the_one_of_version_0_13() {
    let folder = Folder::new("flicker_same");
    let mut scene = folder.plates(0.3, false);
    scene["floor"] = json!(true);
    let sum = picture(&folder, &scene)
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |sum, byte| {
            (sum ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
        });
    assert_eq!(sum, VERSION_0_13_PICTURE, "{sum:#018x}");
}

const VERSION_0_13_PICTURE: u64 = 0x8e5c_d309_26ef_d889;

#[test]
fn a_worn_plate_sinks_into_the_skin_farther_than_its_layer_lifts_it() {
    let folder = Folder::new("flicker_layer");
    let brim = |under: f64| {
        let mut scene = folder.plates(0.0, false);
        let plate = folder.plate("brim", [0, 0, 255], [-3.0, 14.0, 6.0, 6.0], -10.0 - under);
        scene["tiles"][0]["wearables"] = json!([plate]);
        scene.as_object_mut().unwrap().remove("view");
        scene["camera"] = json!({"eye": [0, 1.0, -40], "yaw": 0, "pitch": 0, "fov": 3});
        let blue = |scene: &Value| {
            let pixels = picture(&folder, scene);
            pixels
                .chunks(3)
                .filter(|px| px[2] > 80 && px[0] < 30 && px[1] < 30)
                .count()
        };
        let exact = blue(&scene);
        scene["game_depth"] = json!({});
        (exact, blue(&scene))
    };
    let (exact, lifted) = brim(0.05);
    assert!(exact == 0 && lifted > 100, "{exact} {lifted}");
    assert_eq!(brim(0.5), (0, 0));
}

#[test]
fn the_command_fails_over_the_limit_and_draws_the_marks() {
    let folder = Folder::new("flicker_command");
    let scene = folder.file(
        "scene.json",
        folder.plates(0.0, false).to_string().as_bytes(),
    );
    let marks = folder.0.join("marks.png");
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mc-render"))
            .arg("check-flicker")
            .args(args)
            .output()
            .unwrap()
    };
    let marks_path = marks.to_str().unwrap();
    let over = run(&[
        "--scene",
        &scene,
        "--max-flicker",
        "50",
        "--out",
        marks_path,
    ]);
    assert_eq!(over.status.code(), Some(3));
    let report: Value = serde_json::from_slice(&over.stdout).unwrap();
    assert!(report["eye"].as_f64().unwrap() > 50.0);
    assert!(marks.exists());
    let scoped = run(&["--scene", &scene, "--max-scope-flicker", "50"]);
    assert_eq!(scoped.status.code(), Some(3));
    let allowed = run(&["--scene", &scene, "--max-flicker", "100000"]);
    assert_eq!(allowed.status.code(), Some(0));
    assert_eq!(run(&["--max-flicker", "1"]).status.code(), Some(2));
}

#[test]
fn a_model_by_itself_is_checked_and_its_fighting_cubes_are_named() {
    let folder = Folder::new("flicker_model");
    let box_at = |z: f64| json!({"origin": [-4, 0, z], "size": [8, 8, 8], "uv": [0, 0]});
    let checked = |second: Value| {
        let geo = json!({
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {
                    "identifier": "geometry.van", "texture_width": 16, "texture_height": 16
                },
                "bones": [{"name": "hull", "pivot": [0, 0, 0], "cubes": [box_at(-4.0), second]}]
            }]
        });
        let stripes: Vec<u8> = (0..16 * 16)
            .flat_map(|i| [if i % 2 == 0 { 250 } else { 20 }; 3])
            .collect();
        let ran = Command::new(env!("CARGO_BIN_EXE_mc-render"))
            .args([
                "check-flicker",
                "--geo",
                &folder.file("van.geo.json", geo.to_string().as_bytes()),
                "--texture",
                &folder.file("van.png", &encode_rgb_png(16, 16, &stripes).unwrap()),
            ])
            .output()
            .unwrap();
        assert!(ran.status.success());
        serde_json::from_slice::<Value>(&ran.stdout).unwrap()
    };
    let fighting = checked(json!({"origin": [-3.5, 0, -4], "size": [7, 7, 7], "uv": [3, 1]}));
    let pair = &fighting["looks"][0]["pairs"][0];
    let mut names = [&pair["shown"], &pair["hidden"]].map(|name| name.as_str().unwrap());
    names.sort_unstable();
    assert_eq!(names, ["hull#0", "hull#1"]);
    let apart = checked(box_at(12.0));
    assert_eq!(apart["eye"], 0.0);
}
