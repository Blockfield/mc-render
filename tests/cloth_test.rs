use std::sync::Arc;

use mc_render::assets::decode_png;
use mc_render::bedrock::{BedrockModel, BedrockQuad};
use mc_render::cloth::Wind;
use mc_render::person::{People, PersonScene};
use mc_render::player::{PlayerPose, Wearable};
use mc_render::preview::encode_rgb_png;
use serde_json::{Value, json};

const DOWN: [f64; 3] = [0.0, -1.0, 0.0];
const STILL: Wind = Wind {
    near: DOWN,
    far: DOWN,
    strength: 0.0,
    seconds: 0.0,
};

fn sway(springy: bool) -> Value {
    json!({
        "lift": 60, "side": 20, "breeze": 0, "flutter": 0, "step": 2,
        "springy": springy, "whole": true
    })
}

/// A strip of cloth on the back, sewn at a height of 20 pixels.
fn geometry(springy: bool) -> Value {
    json!({
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.cloth", "texture_width": 16, "texture_height": 16
            },
            "sways": {"strip": sway(springy)},
            "bones": [{"name": "body", "pivot": [0, 24, 0], "cubes": [
                {"origin": [-4, 12, -2], "size": [8, 12, 4], "uv": [0, 0]},
                {"origin": [-2, 12, 3], "size": [4, 8, 0.5], "rotation": [0, 180, 0],
                 "pivot": [0, 20, 3], "sway": "strip",
                 "uv": {"north": {"uv": [0, 0], "uv_size": [4, 8]}}}
            ]}]
        }]
    })
}

fn worn(geometry: &Value) -> Wearable {
    let texture = encode_rgb_png(16, 16, &[200; 16 * 16 * 3]).unwrap();
    Wearable::new(
        BedrockModel::parse(geometry.to_string().as_bytes(), None).unwrap(),
        Arc::new(decode_png(&texture).unwrap()),
    )
}

/// Corners of the strip in the scene, where the player faces -z.
fn strip(worn: &Wearable, wind: Option<Wind>) -> Vec<[f64; 3]> {
    let pose = PlayerPose {
        wind,
        ..PlayerPose::default()
    };
    worn.posed_quads(&pose)
        .iter()
        .flat_map(|(quads, world)| {
            let loose = quads.iter().filter(|quad: &&BedrockQuad| quad.cube == 1);
            loose
                .flat_map(|quad| quad.verts)
                .map(|[x, y, z]| world.apply_point(x.into(), y.into(), z.into()).into())
                .collect::<Vec<_>>()
        })
        .collect()
}

fn lowest(corners: &[[f64; 3]]) -> [f64; 3] {
    let low = |a: &&[f64; 3], b: &&[f64; 3]| a[1].total_cmp(&b[1]);
    *corners.iter().min_by(low).unwrap()
}

#[test]
fn cloth_hangs_as_it_is_sewn_until_the_air_moves() {
    let worn = worn(&geometry(false));
    let sewn = strip(&worn, None);
    let still = strip(&worn, Some(STILL));
    assert_eq!(sewn.len(), 4);
    assert_eq!(still.len(), 4 * 4, "8 pixels in pieces of 2");
    for edge in &sewn {
        let near = |corner: &[f64; 3]| (0..3).all(|i| (corner[i] - edge[i]).abs() < 1e-6);
        assert!(still.iter().any(near), "{edge:?} is not in {still:?}");
    }
}

#[test]
fn a_run_lifts_cloth_off_the_back_and_nothing_presses_it_into_the_body() {
    let worn = worn(&geometry(false));
    let pulled = |z: f64| Wind {
        near: [0.0, -0.6, z],
        far: [0.0, -0.6, z],
        ..STILL
    };
    let still = lowest(&strip(&worn, Some(STILL)));
    let run = lowest(&strip(&worn, Some(pulled(0.8))));
    let back = lowest(&strip(&worn, Some(pulled(-0.8))));
    assert!(
        run[2] > still[2] + 0.2 && run[1] > still[1] + 0.03,
        "{run:?}"
    );
    assert!((back[2] - still[2]).abs() < 1e-6, "{back:?}");
}

#[test]
fn the_seam_stays_in_place_when_cloth_leans_sideways() {
    let worn = worn(&geometry(false));
    let aside = Wind {
        near: [0.8, -0.6, 0.0],
        far: [0.8, -0.6, 0.0],
        ..STILL
    };
    let (still, leaning) = (strip(&worn, Some(STILL)), strip(&worn, Some(aside)));
    let highest = still.iter().map(|corner| corner[1]).fold(0.0, f64::max);
    for (before, after) in still.iter().zip(&leaning) {
        let moved = after[0] - before[0];
        if before[1] > highest - 1e-6 {
            assert!(moved.abs() < 1e-6, "the seam moved by {moved}");
        } else {
            assert!(moved > 0.03, "the cloth moved by {moved}");
        }
    }
}

#[test]
fn a_springy_part_leans_by_the_drift_of_the_air() {
    let worn = worn(&geometry(true));
    let run = Wind {
        near: [0.0, -0.6, 0.8],
        far: DOWN,
        ..STILL
    };
    let (still, run) = (strip(&worn, Some(STILL)), strip(&worn, Some(run)));
    let turned = (0.8 * 60.0f64).to_radians().sin() * 8.0 * 0.9375 / 16.0;
    let moved = lowest(&run)[2] - lowest(&still)[2];
    assert!((moved - turned).abs() < 0.01, "{moved} instead of {turned}");
}

#[test]
fn a_loose_cube_needs_a_known_sway_and_a_seam() {
    let error = |change: fn(&mut Value)| {
        let mut geometry = geometry(false);
        change(&mut geometry["minecraft:geometry"][0]);
        BedrockModel::parse(geometry.to_string().as_bytes(), None).unwrap_err()
    };
    let unknown = error(|model| model["bones"][0]["cubes"][1]["sway"] = json!("flag"));
    assert!(unknown.contains("no sway \"flag\""), "{unknown}");
    let unsewn = error(|model| {
        let cube = &mut model["bones"][0]["cubes"][1];
        cube.as_object_mut().unwrap().remove("pivot");
    });
    assert!(unsewn.contains("needs a pivot"), "{unsewn}");
}

/// Red of the white of an eye on the skin that is drawn when none is given.
const WHITE_OF_THE_EYE: f64 = 240.0;

/// Red of the brightest pixel, which is the white of an eye, seen from the front at `pitch`.
fn white_of_the_eye(light: &str, pitch: f64) -> f64 {
    let scene = json!({
        "tiles": [{"frames": [{
            "body": [0, 0, 0, 0, 0, 0],
            "parts": [
                [0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [-5, 2, 0, 0, 0, 0, 0],
                [5, 2, 0, 0, 0, 0, 0], [-1.9, 12, 0, 0, 0, 0, 0], [1.9, 12, 0, 0, 0, 0, 0]
            ]
        }]}],
        "view": [0, pitch], "width": 256, "height": 256, "light": light, "smooth": false,
        "background": "transparent"
    });
    let scene = PersonScene::parse(scene.to_string().as_bytes()).unwrap();
    let name = format!("mc_render_{light}_{pitch}_{}.png", std::process::id());
    let out = std::env::temp_dir().join(name);
    People::load(&scene, None)
        .unwrap()
        .write_image(&out)
        .unwrap();
    let picture = decode_png(&std::fs::read(&out).unwrap()).unwrap();
    std::fs::remove_file(&out).unwrap();
    f64::from(picture.pix.iter().map(|texel| texel.r).max().unwrap())
}

#[test]
fn the_lights_of_the_game_stand_still_over_the_world() {
    let to_the_north = 0.7 / f64::sqrt(0.2 * 0.2 + 1.0 + 0.7 * 0.7);
    let expected = WHITE_OF_THE_EYE * (to_the_north * 0.6 + 0.4);
    for pitch in [0.0, 40.0] {
        let shown = white_of_the_eye("game", pitch);
        assert!((shown - expected).abs() < 2.0, "{shown} at {pitch}");
    }
    assert!((white_of_the_eye("studio", 0.0) - white_of_the_eye("studio", 40.0)).abs() > 5.0);
}
