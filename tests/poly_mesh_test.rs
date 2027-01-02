use mc_render::bedrock::BedrockModel;
use serde_json::{Value, json};

fn geometry(corner: usize) -> Value {
    json!({"format_version": "1.12.0", "minecraft:geometry": [{
        "description": {
            "identifier": "geometry.sail", "texture_width": 16, "texture_height": 16
        },
        "bones": [{"name": "sail", "pivot": [0, 0, 0], "poly_mesh": {
            "normalized_uvs": true,
            "positions": [[0, 0, 0], [16, 0, 0], [0, 16, 0]],
            "normals": [[0, 0, -1]],
            "uvs": [[0, 0], [1, 0], [0, 1]],
            "polys": [[[0, 0, 0], [1, 0, 1], [corner, 0, 2]]]
        }}]
    }]})
}

fn parse(geometry: &Value) -> Result<BedrockModel, String> {
    BedrockModel::parse(geometry.to_string().as_bytes(), None)
}

#[test]
fn a_triangle_is_a_face_with_its_last_corner_twice() {
    let model = parse(&geometry(2)).unwrap();
    let bone = &model.bones[0];
    assert_eq!(bone.cube_ends, [1]);
    let quad = &bone.quads[0];
    assert_eq!(quad.verts[2], quad.verts[3]);
    assert_ne!(quad.verts[1], quad.verts[2]);
    assert_eq!(quad.uvs[1], [1.0, 0.0]);
    assert_eq!(quad.uvs[2], [0.0, 1.0]);
    assert_eq!(quad.normal, [0.0, 0.0, -1.0]);
}

#[test]
fn a_corner_that_does_not_exist_is_an_error() {
    let error = parse(&geometry(3)).err().unwrap();
    assert!(error.contains("points past its lists"), "{error}");
}
