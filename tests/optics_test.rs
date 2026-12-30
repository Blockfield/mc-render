use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use mc_render::assets::decode_png;
use mc_render::optics::{AimTrack, AttachmentDisplay, Laser};
use mc_render::preview::encode_rgba_png;
use serde_json::{Value, json};

const SIZE: usize = 96;
const BODY: [u8; 4] = [40, 220, 40, 255];
const LENS: [u8; 4] = [40, 40, 220, 255];
const MARK: [u8; 4] = [220, 40, 40, 255];
const TIP: [u8; 4] = [220, 220, 40, 255];

static SHOTS: AtomicUsize = AtomicUsize::new(0);

struct Bench {
    dir: PathBuf,
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn bone(name: &str, pivot: [f64; 3], origin: [f64; 3], size: [f64; 3], texel: usize) -> Value {
    let face = json!({"uv": [texel, 0], "uv_size": [1, 1]});
    let faces: serde_json::Map<String, Value> = ["north", "south", "east", "west", "up", "down"]
        .map(|side| (side.to_owned(), face.clone()))
        .into_iter()
        .collect();
    json!({"name": name, "pivot": pivot, "cubes": [{"origin": origin, "size": size, "uv": faces}]})
}

fn point(name: &str, pivot: [f64; 3]) -> Value {
    json!({"name": name, "pivot": pivot})
}

fn geometry(bones: &[Value]) -> Vec<u8> {
    json!({
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.test", "texture_width": 4, "texture_height": 1},
            "bones": bones,
        }]
    })
    .to_string()
    .into_bytes()
}

fn gun() -> Vec<u8> {
    let mut magazine = point("spare", [0.0; 3]);
    magazine["parent"] = json!("attachment_adapter");
    let mut adapter = bone("tube", [0.0; 3], [-1.0, -9.0, 0.0], [2.0, 2.0, 4.0], 0);
    adapter["parent"] = json!("attachment_adapter");
    geometry(&[
        point("scope_pos", [0.0, 4.0, 0.0]),
        point("muzzle_pos", [0.0, 0.0, -20.0]),
        point("iron_view", [0.0, 6.0, 20.0]),
        point("idle_view", [-4.0, 8.0, 20.0]),
        point("attachment_adapter", [0.0; 3]),
        magazine,
        adapter,
        bone("mount", [0.0; 3], [-1.0, 1.0, -2.0], [2.0, 1.0, 4.0], 1),
        bone(
            "muzzle_default",
            [0.0; 3],
            [-1.0, -1.0, -24.0],
            [2.0, 2.0, 4.0],
            3,
        ),
    ])
}

/// An eyepiece above or inside a body of this height.
fn optic(height: f64) -> Vec<u8> {
    geometry(&[
        point("scope_view", [0.0, 3.0, 12.0]),
        bone(
            "scope_body",
            [0.0; 3],
            [-3.0, 0.0, -4.0],
            [6.0, height, 4.0],
            0,
        ),
        bone(
            "ocular",
            [0.0, 3.0, 0.5],
            [-2.0, 1.0, 0.4],
            [4.0, 4.0, 0.1],
            1,
        ),
        bone(
            "division",
            [0.0, 3.0, -40.0],
            [-2.0, 1.0, -40.0],
            [4.0, 4.0, 0.1],
            2,
        ),
    ])
}

impl Bench {
    fn new() -> Self {
        let id = SHOTS.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("mc_render_optics_{}_{id}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bench = Self { dir };
        bench.write("gun.json", &gun());
        bench.write("scope.json", &optic(6.0));
        bench.write("sight.json", &optic(1.0));
        let pointer = geometry(&[point("laser_beam", [0.0, 0.0, 0.0])]);
        bench.write("pointer.json", &pointer);
        let texels = [BODY, LENS, MARK, TIP].concat();
        bench.write("paint.png", &encode_rgba_png(4, 1, &texels).unwrap());
        bench
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        std::fs::write(self.dir.join(name), bytes).unwrap();
    }

    /// The picture of the gun that wears `model` on `target` with this display file.
    fn shot(&self, view: &str, target: &str, model: &str, display: &Value) -> Shot {
        self.shot_with(view, target, model, display, &[])
    }

    fn shot_with(
        &self,
        view: &str,
        target: &str,
        model: &str,
        display: &Value,
        options: &[&str],
    ) -> Shot {
        self.write("display.json", display.to_string().as_bytes());
        let at = |name: &str| self.dir.join(name).display().to_string();
        let worn = format!(
            "{target}={}:{}:display={}",
            at(model),
            at("paint.png"),
            at("display.json")
        );
        let size = SIZE.to_string();
        let done = Command::new(env!("CARGO_BIN_EXE_mc-render"))
            .args(["preview-weapon", "--geo", &at("gun.json")])
            .args(["--texture", &at("paint.png"), "--attach", &worn])
            .args(["--view", view, "--width", &size, "--height", &size])
            .args(options)
            .args(["--ssaa", "1", "--transparent", "--out", &at("shot.png")])
            .output()
            .unwrap();
        assert!(done.status.success(), "{done:?}");
        let png = std::fs::read(self.dir.join("shot.png")).unwrap();
        let pixels = decode_png(&png).unwrap().pix;
        Shot(pixels.iter().map(|p| [p.r, p.g, p.b, p.a]).collect())
    }
}

struct Shot(Vec<[u8; 4]>);

impl Shot {
    fn middle(&self) -> [u8; 4] {
        self.0[SIZE * SIZE / 2 + SIZE / 2]
    }

    fn painted(&self, color: [u8; 4]) -> usize {
        self.0.iter().filter(|pixel| is(**pixel, color)).count()
    }
}

/// Whether a shaded pixel carries this paint.
fn is(pixel: [u8; 4], paint: [u8; 4]) -> bool {
    pixel[3] == 255 && (0..3).all(|k| (pixel[k] > 90) == (paint[k] > 90))
}

#[test]
fn an_aimed_scope_shows_its_mark_through_the_open_lens_and_a_lowered_one_is_shut() {
    let bench = Bench::new();
    let display = json!({"scope": true, "show_mount": false, "views_fov": [40.0]});
    let aimed = bench.shot("ads", "scope_pos", "scope.json", &display);
    assert!(is(aimed.middle(), MARK), "{:?}", aimed.middle());
    assert_eq!(aimed.painted(LENS), 0, "the lens is open");
    assert!(aimed.painted(BODY) > 100, "the body frames the lens");

    let lowered = bench.shot("firstperson", "scope_pos", "scope.json", &display);
    assert_eq!(lowered.painted(MARK), 0);
    assert!(lowered.painted(LENS) > 20, "the eyepiece is shut");
}

#[test]
fn an_aim_track_opens_the_scope_and_narrows_the_view_of_a_gun_the_clip_brings_to_the_eye() {
    let bench = Bench::new();
    let display = json!({"scope": true, "show_mount": false, "views_fov": [40.0]});
    let mut gun: Value = serde_json::from_slice(&gun()).unwrap();
    let bones = gun["minecraft:geometry"][0]["bones"]
        .as_array_mut()
        .unwrap();
    let eye = bones.iter_mut().find(|bone| bone["name"] == "idle_view");
    eye.unwrap()["pivot"] = json!([0.0, 7.0, 12.0]);
    bench.write("gun.json", gun.to_string().as_bytes());
    let seen = |raised: f64, fov: f64| {
        let track = json!([[0.0, raised, fov], [1.0, raised, fov]]);
        bench.write("aim.json", track.to_string().as_bytes());
        let path = bench.dir.join("aim.json").display().to_string();
        let options = ["--aim", path.as_str()];
        bench.shot_with("firstperson", "scope_pos", "scope.json", &display, &options)
    };
    let (lowered, raised, near) = (seen(0.0, 70.0), seen(1.0, 70.0), seen(1.0, 50.0));
    assert_eq!(lowered.painted(MARK), 0);
    assert!(is(raised.middle(), MARK), "{:?}", raised.middle());
    assert!(near.painted(MARK) > raised.painted(MARK) * 3 / 2);
}

#[test]
fn an_aim_track_is_read_between_its_keys_and_kept_beyond_them() {
    let track = AimTrack::parse(b"[[1, 0, 70], [2, 1, 30]]").unwrap();
    assert_eq!(track.at(0.0), (0.0, 70.0));
    assert_eq!(track.at(1.5), (0.5, 50.0));
    assert_eq!(track.at(9.0), (1.0, 30.0));
    for wrong in ["[]", "[[1, 0, 70], [1, 1, 30]]", "[[0, 0, 180]]", "{}"] {
        assert!(AimTrack::parse(wrong.as_bytes()).is_err(), "{wrong}");
    }
}

#[test]
fn a_sight_draws_its_mark_for_the_shooter_alone() {
    let bench = Bench::new();
    let display = json!({"sight": true, "zoom": [1.2], "fov": 40});
    let aimed = bench.shot("ads", "scope_pos", "sight.json", &display);
    assert!(is(aimed.middle(), MARK), "{:?}", aimed.middle());
    let outside = bench.shot("left", "scope_pos", "sight.json", &display);
    assert_eq!(outside.painted(MARK), 0, "an onlooker sees no mark");
    assert!(outside.painted(BODY) > 20);
}

#[test]
fn a_view_the_scope_lacks_is_its_first_one() {
    let bench = Bench::new();
    let display = json!({"scope": true, "show_mount": false, "views": [2], "views_fov": [40.0]});
    let aimed = bench.shot("ads", "scope_pos", "scope.json", &display);
    assert!(is(aimed.middle(), MARK), "{:?}", aimed.middle());
}

#[test]
fn an_attachment_shows_and_hides_parts_of_the_gun() {
    let bench = Bench::new();
    let seen = |target, display: Value, paint| {
        bench
            .shot("left", target, "pointer.json", &display)
            .painted(paint)
            > 0
    };
    assert!(seen("scope_pos", json!({"sight": true}), LENS), "the rail");
    assert!(!seen("scope_pos", json!({"show_mount": false}), LENS));
    assert!(!seen("muzzle_pos", json!({}), TIP), "the muzzle gives way");
    assert!(seen("muzzle_pos", json!({"show_muzzle": true}), TIP));
    assert!(!seen("muzzle_pos", json!({}), BODY));
    assert!(seen("muzzle_pos", json!({"adapter": "tube"}), BODY));
}

#[test]
fn the_laser_shines_for_the_shooter_and_not_in_the_studio() {
    let bench = Bench::new();
    let laser = json!({"laser": {"default_color": "0x00ffff", "length": 40, "width": 0.2}});
    let glow = |shot: &Shot| {
        let lit = |p: &&[u8; 4]| p[0] == 0 && p[1] > 200 && p[2] > 200;
        shot.0.iter().filter(lit).count()
    };
    let own = bench.shot("firstperson", "muzzle_pos", "pointer.json", &laser);
    assert!(glow(&own) > 5);
    let studio = bench.shot("left", "muzzle_pos", "pointer.json", &laser);
    assert_eq!(glow(&studio), 0);
}

#[test]
fn a_display_file_names_the_view_and_the_field_of_view_of_every_zoom_step() {
    let display = json!({"scope": true, "views": [2, 1], "views_fov": [50.0, 60.0]});
    let display = AttachmentDisplay::parse(display.to_string().as_bytes()).unwrap();
    let steps = [0, 1, 2].map(|zoom| (display.view_bone(zoom), display.fov(zoom)));
    assert_eq!(steps[0], ("scope_view_2".to_owned(), Some(50.0)));
    assert_eq!(steps[1], ("scope_view".to_owned(), Some(60.0)));
    assert_eq!(steps[2], steps[0]);

    let plain = AttachmentDisplay::parse(b"{}").unwrap();
    assert_eq!(plain.fov(3), Some(70.0));
    assert!(plain.show_mount && !plain.show_muzzle && !plain.has_lens());
    let red = Laser {
        color: [1.0, 0.0, 0.0],
        own: (25.0, 0.008),
        others: (2.0, 0.008),
    };
    assert_eq!(plain.laser, red);
    assert!(AttachmentDisplay::parse(b"{").is_err());
}

#[test]
fn a_scope_drawn_on_its_own_keeps_the_mount_that_a_bare_gun_hides() {
    let bench = Bench::new();
    let rail = || bone("mount", [0.0; 3], [-3.0, 0.0, -3.0], [6.0, 6.0, 6.0], 0);
    let alone = |name: &str, bones: &[Value]| {
        bench.write(name, &geometry(bones));
        let at = |name: &str| bench.dir.join(name).display().to_string();
        let size = SIZE.to_string();
        let done = Command::new(env!("CARGO_BIN_EXE_mc-render"))
            .args(["preview-weapon", "--geo", &at(name)])
            .args(["--texture", &at("paint.png"), "--view", "left"])
            .args(["--width", &size, "--height", &size, "--ssaa", "1"])
            .args(["--transparent", "--out", &at("alone.png")])
            .output()
            .unwrap();
        assert!(done.status.success(), "{done:?}");
        let png = std::fs::read(bench.dir.join("alone.png")).unwrap();
        let pixels = decode_png(&png).unwrap().pix;
        Shot(pixels.iter().map(|p| [p.r, p.g, p.b, p.a]).collect()).painted(BODY)
    };
    let foot = bone("foot", [0.0; 3], [-1.0, -2.0, -1.0], [2.0, 1.0, 2.0], 1);
    let scope = [point("scope_view", [0.0, 3.0, 12.0]), foot.clone(), rail()];
    let gun = [point("iron_view", [0.0, 6.0, 20.0]), foot, rail()];
    assert!(alone("lone_scope.json", &scope) > 100);
    assert_eq!(alone("bare_gun.json", &gun), 0);
}
