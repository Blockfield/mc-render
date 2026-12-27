use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use rustc_hash::FxHashSet;

use mc_render::assets::{AssetPack, decode_png};
use mc_render::bedrock::{
    BedrockAnimationSet, BedrockModel, BedrockPoseOverrides, is_default_additive_clip,
};
use mc_render::flicker::check_model_flicker;
use mc_render::optics::AttachmentDisplay;
use mc_render::person::{Held, People, PersonScene};
use mc_render::player::{
    PlayerAnimationSet, VanillaStance, Wearable, load_armor_texture, load_player_skin,
    parse_hex_tint,
};
use mc_render::preview::{
    BenchMetrics, BgMode, CharacterAppearance, CharacterRenderConfig, CharacterView,
    ItemRenderConfig, ItemRenderMesh, ItemView, LoadedSceneEntity, MeshRenderer, PassengerSpec,
    SceneBlueprint, ViewScratch, WeaponAssembly, WeaponAttachment, WeaponRenderConfig, WeaponView,
    auto_frame_camera, build_block_preview_scene, build_scene_blueprint, load_blueprint_entities,
    parse_passenger_spec, parse_yaw_pitch, peak_rss_kb, render_character_sheet,
    render_character_single, render_character_video, render_item_sheet, render_item_single,
    render_item_video, render_scene_contact_sheet_with_entities, render_scene_frame_with_entities,
    render_scene_turntable_with_entities, render_weapon_contact_sheet_with_config,
    render_weapon_filmstrip_with_config, render_weapon_scenario_sheet,
    render_weapon_video_with_config, write_image_output,
};
use mc_render::renderer::{Backdrop, Camera, render_panorama, render_png_env};
use mc_render::sky::{Environment, Weather};
use mc_render::tacz::{
    GunDataParams, GunState, ScenarioTimeline, WeaponScenario, merge_default_animations,
};
use mc_render::worker::run_stdio_loop;
use mc_render::world::load_world;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const DEFAULT_ASSETS_PATH: &str = "/assets/render-assets.zip";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "-h" || a == "--help") {
        print_usage();
        return ExitCode::SUCCESS;
    }
    if args.first().is_some_and(|a| a == "-V" || a == "--version") {
        println!("mc-render {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    match args.first().map(String::as_str) {
        Some("encode-webp") => {
            let mut input = Vec::new();
            let quality = args.get(1).map_or(90, |v| parse_or_exit("quality", v));
            let result = io::stdin()
                .take(48 << 20)
                .read_to_end(&mut input)
                .map_err(|e| e.to_string())
                .and_then(|_| mc_render::webp::encode(&input, quality))
                .and_then(|data| io::stdout().write_all(&data).map_err(|e| e.to_string()));
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("mc-render: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("render") => run_oneshot(&args[1..]),
        Some("worker") => run_worker(&args[1..]),
        Some("preview-block") => run_preview_block(&args[1..]),
        Some("preview-scene") => run_preview_scene(&args[1..]),
        Some("preview-weapon") => run_preview_weapon(&args[1..], "preview-weapon"),
        Some("preview-entity") => run_preview_weapon(&args[1..], "preview-entity"),
        Some("preview-character") => run_preview_character(&args[1..]),
        Some("preview-person") => run_preview_person(&args[1..]),
        Some("check-flicker") => run_check_flicker(&args[1..]),
        Some("preview-item") => run_preview_item(&args[1..]),
        _ => run_worker(&args),
    }
}

fn resolve_assets_path(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    for env_key in ["MC_RENDER_ASSETS", "CP_RENDER_ASSETS"] {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    let default = Path::new(DEFAULT_ASSETS_PATH);
    if default.is_file() {
        return Some(default.to_path_buf());
    }
    None
}

fn load_assets_optional(
    explicit_zip: Option<PathBuf>,
    override_dirs: &[PathBuf],
) -> Result<Option<AssetPack>, String> {
    let base_zip = resolve_assets_path(explicit_zip);
    if base_zip.is_none() && override_dirs.is_empty() {
        return Ok(None);
    }
    AssetPack::open_layered(base_zip.as_deref(), override_dirs).map(Some)
}

fn run_worker(args: &[String]) -> ExitCode {
    let mut assets_path: Option<PathBuf> = None;
    let mut assets_dirs: Vec<PathBuf> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--assets" if i + 1 < args.len() => {
                assets_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--assets-dir" if i + 1 < args.len() => {
                assets_dirs.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("mc-render: unknown flag {other:?}");
                return ExitCode::from(2);
            }
        }
    }
    let assets = match load_assets_optional(assets_path, &assets_dirs) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("mc-render: {err}");
            return ExitCode::FAILURE;
        }
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    if let Err(err) = run_stdio_loop(BufReader::new(stdin.lock()), stdout.lock(), assets.as_ref()) {
        eprintln!("mc-render: io error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run_oneshot(args: &[String]) -> ExitCode {
    let mut assets_path: Option<PathBuf> = None;
    let mut assets_dirs: Vec<PathBuf> = Vec::new();
    let mut world_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut cam = Camera {
        x: 0.0,
        y: 72.0,
        z: 0.0,
        yaw: 0.0,
        pitch: 0.0,
        fov: 75.0,
        width: 1280,
        height: 720,
        night_vision: false,
        view_distance: None,
    };
    let mut env = Environment::default();
    let mut panorama = false;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        if key == "--panorama" {
            panorama = true;
            i += 1;
            continue;
        }
        if key == "--night-vision" {
            cam.night_vision = true;
            i += 1;
            continue;
        }
        let next = args.get(i + 1).map(String::as_str);
        match (key, next) {
            ("--assets", Some(v)) => assets_path = Some(PathBuf::from(v)),
            ("--assets-dir", Some(v)) => assets_dirs.push(PathBuf::from(v)),
            ("--world" | "--package", Some(v)) => world_path = Some(PathBuf::from(v)),
            ("--out" | "-o", Some(v)) => out_path = Some(PathBuf::from(v)),
            ("--x", Some(v)) => cam.x = parse_or_exit("--x", v),
            ("--y", Some(v)) => cam.y = parse_or_exit("--y", v),
            ("--z", Some(v)) => cam.z = parse_or_exit("--z", v),
            ("--yaw", Some(v)) => cam.yaw = parse_or_exit("--yaw", v),
            ("--pitch", Some(v)) => cam.pitch = parse_or_exit("--pitch", v),
            ("--fov", Some(v)) => cam.fov = parse_or_exit("--fov", v),
            ("--width", Some(v)) => cam.width = parse_or_exit("--width", v),
            ("--height", Some(v)) => cam.height = parse_or_exit("--height", v),
            ("--time-of-day", Some(v)) => env.time_of_day = Some(parse_or_exit("--time-of-day", v)),
            ("--weather", Some("clear")) => env.weather = Weather::Clear,
            ("--weather", Some("rain")) => env.weather = Weather::Rain,
            ("--weather", Some("thunder")) => env.weather = Weather::Thunder,
            ("--help" | "-h", _) => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            _ => {
                eprintln!("mc-render render: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    let Some(world) = world_path else {
        eprintln!("mc-render render: --world <path.zip|dir> is required");
        return ExitCode::from(2);
    };
    let Some(out) = out_path else {
        eprintln!("mc-render render: --out <file.webp|file.png> is required");
        return ExitCode::from(2);
    };

    let t0 = Instant::now();
    let assets = match load_assets_optional(assets_path, &assets_dirs) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("mc-render: {err}");
            return ExitCode::FAILURE;
        }
    };
    let scene = match load_world(&world, assets.as_ref()) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("mc-render: {err}");
            return ExitCode::FAILURE;
        }
    };
    let warnings = scene.entity_warnings;
    if !warnings.is_empty() {
        eprintln!(
            "mc-render: {} skipped entities, {} missing painting textures, {} displays beyond limits, {} ignored custom model data components, {} items with unsupported visual components, {} builtin items without pack geometry",
            warnings.skipped_entities,
            warnings.missing_painting_textures,
            warnings.display_limit_exceeded,
            warnings.ignored_custom_model_data,
            warnings.unsupported_item_components,
            warnings.unresolved_builtin_items
        );
    }
    let t_load = t0.elapsed();
    for warning in &scene.warnings {
        eprintln!("mc-render: {warning}");
    }
    let result = if panorama {
        cam = cam.panorama();
        render_panorama(&Arc::new(scene), assets.as_ref(), cam, env)
    } else {
        render_png_env(&scene, assets.as_ref(), cam, env)
    };
    let result = if out
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
    {
        result
    } else if out
        .extension()
        .is_none_or(|ext| ext.eq_ignore_ascii_case("webp"))
    {
        result.and_then(|png| mc_render::webp::encode(&png, 90))
    } else {
        Err("use a .webp or .png output path".into())
    };
    let output = match result {
        Ok(b) => b,
        Err(err) => {
            eprintln!("mc-render: {err}");
            return ExitCode::FAILURE;
        }
    };
    let t_render = t0.elapsed() - t_load;
    if let Err(err) = std::fs::write(&out, &output) {
        eprintln!("mc-render: write {}: {err}", out.display());
        return ExitCode::FAILURE;
    }
    eprintln!(
        "rendered {} ({}x{}, {} bytes) load={}ms render={}ms",
        out.display(),
        cam.width,
        cam.height,
        output.len(),
        t_load.as_millis(),
        t_render.as_millis()
    );
    ExitCode::SUCCESS
}

fn run_preview_block(args: &[String]) -> ExitCode {
    let mut block_spec: Option<String> = None;
    let mut variants = false;
    let mut assets_path: Option<PathBuf> = None;
    let mut assets_dirs: Vec<PathBuf> = Vec::new();
    let mut scale_ref = false;
    let mut backdrop = Backdrop::Studio;
    let mut width: u32 = 512;
    let mut height: u32 = 512;
    let mut out_path: Option<PathBuf> = None;
    let mut angle: Option<(f64, f64)> = None;
    let mut turntable: Option<usize> = None;
    let mut turntable_flag = false;
    let mut duration: Option<f64> = None;
    let mut fps: u32 = 30;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "--variants" => {
                variants = true;
                i += 1;
                continue;
            }
            "--scale-ref" => {
                scale_ref = true;
                i += 1;
                continue;
            }
            "--turntable" => {
                turntable_flag = true;
                if let Some(next_tok) = args.get(i + 1)
                    && !next_tok.starts_with('-')
                    && let Ok(n) = next_tok.parse::<usize>()
                {
                    turntable = Some(n);
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            _ => {}
        }
        let next = args.get(i + 1).map(String::as_str);
        match (key, next) {
            ("--block", Some(v)) => block_spec = Some(v.to_owned()),
            ("--assets", Some(v)) => assets_path = Some(PathBuf::from(v)),
            ("--assets-dir", Some(v)) => assets_dirs.push(PathBuf::from(v)),
            ("--backdrop", Some("studio")) => backdrop = Backdrop::Studio,
            ("--backdrop", Some("world")) => backdrop = Backdrop::World,
            ("--width", Some(v)) => width = parse_or_exit("--width", v),
            ("--height", Some(v)) => height = parse_or_exit("--height", v),
            ("--out" | "-o", Some(v)) => out_path = Some(PathBuf::from(v)),
            ("--angle", Some(v)) => match parse_yaw_pitch(v) {
                Ok(a) => angle = Some(a),
                Err(e) => {
                    eprintln!("mc-render preview-block: {e}");
                    return ExitCode::from(2);
                }
            },
            ("--duration", Some(v)) => duration = Some(parse_or_exit("--duration", v)),
            ("--fps", Some(v)) => fps = parse_or_exit::<u32>("--fps", v).clamp(1, 120),
            _ => {
                eprintln!("mc-render preview-block: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    if turntable_flag && turntable.is_none() {
        let secs = duration.unwrap_or(3.0).max(1.0 / f64::from(fps));
        turntable = Some((secs * f64::from(fps)).round().max(1.0) as usize);
    }

    let Some(spec) = block_spec else {
        eprintln!("mc-render preview-block: --block <namespace:id[props]> is required");
        return ExitCode::from(2);
    };
    let Some(out) = out_path else {
        eprintln!("mc-render preview-block: --out <path> is required");
        return ExitCode::from(2);
    };

    let assets = match load_assets_optional(assets_path, &assets_dirs) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("mc-render preview-block: {err}");
            return ExitCode::FAILURE;
        }
    };
    let (scene, bounds) =
        match build_block_preview_scene(assets.as_ref(), &spec, variants, scale_ref) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("mc-render preview-block: {err}");
                return ExitCode::FAILURE;
            }
        };

    finish_scene_preview(
        "preview-block",
        &scene,
        assets.as_ref(),
        &[],
        bounds,
        width,
        height,
        backdrop,
        angle,
        turntable,
        fps,
        &out,
    )
}

fn run_preview_scene(args: &[String]) -> ExitCode {
    let mut scene_path: Option<PathBuf> = None;
    let mut assets_path: Option<PathBuf> = None;
    let mut assets_dirs: Vec<PathBuf> = Vec::new();
    let mut scale_ref = false;
    let mut backdrop = Backdrop::Studio;
    let mut width: u32 = 512;
    let mut height: u32 = 512;
    let mut out_path: Option<PathBuf> = None;
    let mut angle: Option<(f64, f64)> = None;
    let mut turntable: Option<usize> = None;
    let mut turntable_flag = false;
    let mut duration: Option<f64> = None;
    let mut fps: u32 = 30;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "--scale-ref" => {
                scale_ref = true;
                i += 1;
                continue;
            }
            "--turntable" => {
                turntable_flag = true;
                if let Some(next_tok) = args.get(i + 1)
                    && !next_tok.starts_with('-')
                    && let Ok(n) = next_tok.parse::<usize>()
                {
                    turntable = Some(n);
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            _ => {}
        }
        let next = args.get(i + 1).map(String::as_str);
        match (key, next) {
            ("--scene", Some(v)) => scene_path = Some(PathBuf::from(v)),
            ("--assets", Some(v)) => assets_path = Some(PathBuf::from(v)),
            ("--assets-dir", Some(v)) => assets_dirs.push(PathBuf::from(v)),
            ("--backdrop", Some("studio")) => backdrop = Backdrop::Studio,
            ("--backdrop", Some("world")) => backdrop = Backdrop::World,
            ("--width", Some(v)) => width = parse_or_exit("--width", v),
            ("--height", Some(v)) => height = parse_or_exit("--height", v),
            ("--out" | "-o", Some(v)) => out_path = Some(PathBuf::from(v)),
            ("--angle", Some(v)) => match parse_yaw_pitch(v) {
                Ok(a) => angle = Some(a),
                Err(e) => {
                    eprintln!("mc-render preview-scene: {e}");
                    return ExitCode::from(2);
                }
            },
            ("--duration", Some(v)) => duration = Some(parse_or_exit("--duration", v)),
            ("--fps", Some(v)) => fps = parse_or_exit::<u32>("--fps", v).clamp(1, 120),
            _ => {
                eprintln!("mc-render preview-scene: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    if turntable_flag && turntable.is_none() {
        let secs = duration.unwrap_or(3.0).max(1.0 / f64::from(fps));
        turntable = Some((secs * f64::from(fps)).round().max(1.0) as usize);
    }

    let Some(bp_path) = scene_path else {
        eprintln!("mc-render preview-scene: --scene <blueprint.json> is required");
        return ExitCode::from(2);
    };
    let Some(out) = out_path else {
        eprintln!("mc-render preview-scene: --out <path> is required");
        return ExitCode::from(2);
    };

    let raw = match std::fs::read(&bp_path) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("mc-render preview-scene: read {}: {err}", bp_path.display());
            return ExitCode::FAILURE;
        }
    };
    let blueprint: SceneBlueprint = match serde_json::from_slice(&raw) {
        Ok(b) => b,
        Err(err) => {
            eprintln!(
                "mc-render preview-scene: invalid blueprint {}: {err}",
                bp_path.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let assets = match load_assets_optional(assets_path, &assets_dirs) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("mc-render preview-scene: {err}");
            return ExitCode::FAILURE;
        }
    };
    let has_blocks = !blueprint.blocks.is_empty() || !blueprint.layers.is_empty();
    let (scene, mut bounds) = match build_scene_blueprint(assets.as_ref(), &blueprint, scale_ref) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("mc-render preview-scene: {err}");
            return ExitCode::FAILURE;
        }
    };
    let entities = match load_blueprint_entities(&blueprint, bp_path.parent()) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("mc-render preview-scene: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut ent_bounds: Option<mc_render::math::Aabb> = None;
    for ent in &entities {
        if let Some(eb) = ent.bounds {
            ent_bounds = Some(ent_bounds.map_or(eb, |cur| cur.union(eb)));
        }
    }
    if let Some(eb) = ent_bounds {
        bounds = if has_blocks || scale_ref || blueprint.scale_ref {
            bounds.union(eb)
        } else {
            eb
        };
    }

    finish_scene_preview(
        "preview-scene",
        &scene,
        assets.as_ref(),
        &entities,
        bounds,
        width,
        height,
        backdrop,
        angle,
        turntable,
        fps,
        &out,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_scene_preview(
    subcmd: &str,
    scene: &mc_render::world::WorldScene,
    assets: Option<&AssetPack>,
    entities: &[LoadedSceneEntity],
    bounds: mc_render::math::Aabb,
    width: u32,
    height: u32,
    backdrop: Backdrop,
    angle: Option<(f64, f64)>,
    turntable: Option<usize>,
    fps: u32,
    out: &Path,
) -> ExitCode {
    let t0 = Instant::now();
    if let Some(frames) = turntable {
        if let Err(err) = render_scene_turntable_with_entities(
            scene, assets, entities, bounds, width, height, frames, fps, backdrop, out,
        ) {
            eprintln!("mc-render {subcmd}: {err}");
            return ExitCode::FAILURE;
        }
        eprintln!(
            "rendered turntable {} ({}x{}, {} frames @ {}fps) in {}ms",
            out.display(),
            width,
            height,
            frames,
            fps,
            t0.elapsed().as_millis()
        );
        return ExitCode::SUCCESS;
    }

    let (out_w, out_h, rgb) = if let Some((yaw, pitch)) = angle {
        let cam = auto_frame_camera(bounds, yaw, pitch, 36.0, width, height, 0.14);
        let (norm, rgb) = render_scene_frame_with_entities(scene, assets, entities, cam, backdrop);
        (norm.width, norm.height, rgb)
    } else {
        render_scene_contact_sheet_with_entities(
            scene, assets, entities, bounds, width, height, backdrop,
        )
    };

    match write_image_output(out, out_w, out_h, &rgb, false) {
        Ok(bytes) => {
            eprintln!(
                "rendered {} ({}x{}, {} bytes) in {}ms",
                out.display(),
                out_w,
                out_h,
                bytes,
                t0.elapsed().as_millis()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("mc-render {subcmd}: {err}");
            ExitCode::FAILURE
        }
    }
}

struct AttachSpec {
    target: String,
    geo: PathBuf,
    texture: PathBuf,
    scale: f64,
    display: Option<PathBuf>,
    zoom: usize,
}

fn parse_attach_spec(spec: &str) -> Result<AttachSpec, String> {
    let malformed = || {
        format!(
            "invalid --attach {spec:?}: expected <bone_or_locator>=<geo.json>:<tex.png>\
             [:scale=1.0][:display=<display.json>][:zoom=<step>]"
        )
    };
    let (target, rest) = spec.split_once('=').ok_or_else(malformed)?;
    if target.trim().is_empty() {
        return Err(format!("empty attachment target in {spec:?}"));
    }
    let mut fields = rest.split(':');
    let (Some(geo), Some(texture)) = (fields.next(), fields.next()) else {
        return Err(malformed());
    };
    let mut parsed = AttachSpec {
        target: target.trim().to_owned(),
        geo: PathBuf::from(geo),
        texture: PathBuf::from(texture),
        scale: 1.0,
        display: None,
        zoom: 0,
    };
    for field in fields {
        match field.split_once('=') {
            Some(("scale", value)) => {
                parsed.scale = value
                    .parse()
                    .map_err(|_| format!("invalid attachment scale {value:?} in {spec:?}"))?;
                if !parsed.scale.is_finite() || parsed.scale <= 0.0 {
                    return Err(format!("attachment scale must be positive in {spec:?}"));
                }
            }
            Some(("display", value)) => parsed.display = Some(PathBuf::from(value)),
            Some(("zoom", value)) => {
                parsed.zoom = value
                    .parse()
                    .map_err(|_| format!("invalid attachment zoom {value:?} in {spec:?}"))?;
            }
            _ => return Err(malformed()),
        }
    }
    Ok(parsed)
}

fn load_attachment(spec: &str) -> Result<WeaponAttachment, String> {
    let read =
        |path: &Path| std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()));
    let spec = parse_attach_spec(spec)?;
    let model = BedrockModel::parse(&read(&spec.geo)?, None)
        .map_err(|e| format!("attachment {}: {e}", spec.geo.display()))?;
    let texture = load_texture_file(&spec.texture)?;
    let worn = WeaponAttachment::new(spec.target, model, texture, spec.scale);
    let Some(path) = spec.display else {
        return Ok(worn);
    };
    let display =
        AttachmentDisplay::parse(&read(&path)?).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(worn.with_display(display, spec.zoom))
}

fn load_texture_file(path: &Path) -> Result<Arc<mc_render::assets::TexImage>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    decode_png(&bytes)
        .map(Arc::new)
        .ok_or_else(|| format!("invalid PNG texture: {}", path.display()))
}

#[derive(Default)]
struct CharacterCliArgs {
    skin_path: Option<PathBuf>,
    slim: bool,
    hide_skin_outer: bool,
    keep_skin_outer: bool,
    armor_layer1_path: Option<PathBuf>,
    armor_layer2_path: Option<PathBuf>,
    armor_tint: Option<String>,
    wearable_specs: Vec<String>,
}

impl CharacterCliArgs {
    fn try_consume(&mut self, args: &[String], idx: &mut usize) -> bool {
        let key = args[*idx].as_str();
        match key {
            "--slim" => {
                self.slim = true;
                *idx += 1;
                return true;
            }
            "--hide-skin-outer" => {
                self.hide_skin_outer = true;
                *idx += 1;
                return true;
            }
            "--keep-skin-outer" => {
                self.keep_skin_outer = true;
                *idx += 1;
                return true;
            }
            _ => {}
        }
        let Some(val) = args.get(*idx + 1).map(String::as_str) else {
            return false;
        };
        match key {
            "--skin" => self.skin_path = Some(PathBuf::from(val)),
            "--armor-layer1" => self.armor_layer1_path = Some(PathBuf::from(val)),
            "--armor-layer2" => self.armor_layer2_path = Some(PathBuf::from(val)),
            "--armor-tint" => self.armor_tint = Some(val.to_owned()),
            "--wearable" => self.wearable_specs.push(val.to_owned()),
            _ => return false,
        }
        *idx += 2;
        true
    }

    fn load(&self) -> Result<CharacterAppearance, String> {
        let skin = match &self.skin_path {
            Some(p) => Some(load_player_skin(p)?),
            None => None,
        };
        let tint = match &self.armor_tint {
            Some(spec) => Some(parse_hex_tint(spec)?),
            None => None,
        };
        let armor_layer1 = match &self.armor_layer1_path {
            Some(p) => Some(load_armor_texture(p, tint)?),
            None => None,
        };
        let armor_layer2 = match &self.armor_layer2_path {
            Some(p) => Some(load_armor_texture(p, tint)?),
            None => None,
        };
        let mut wearables = Vec::with_capacity(self.wearable_specs.len());
        for spec in &self.wearable_specs {
            let Some((geo_str, tex_str)) = spec.split_once('=') else {
                return Err(format!(
                    "invalid --wearable {spec:?}: expected <geo.json>=<tex.png>"
                ));
            };
            let w = Wearable::load(Path::new(geo_str.trim()), Path::new(tex_str.trim()))?;
            wearables.push(Arc::new(w));
        }
        Ok(CharacterAppearance {
            skin,
            slim: self.slim,
            hide_skin_outer: self.hide_skin_outer,
            keep_skin_outer: self.keep_skin_outer,
            armor_layer1,
            armor_layer2,
            wearables,
        })
    }
}

fn parse_bone_vec3_spec(flag: &str, spec: &str) -> Result<(String, [f64; 3]), String> {
    let Some((bone, vals)) = spec.split_once('=') else {
        return Err(format!(
            "invalid {flag} {spec:?}: expected <bone>=<x>,<y>,<z>"
        ));
    };
    let bone = bone.trim();
    if bone.is_empty() {
        return Err(format!("empty bone name in {flag} {spec:?}"));
    }
    let parts: Vec<&str> = vals.split(',').collect();
    if parts.len() != 3 {
        return Err(format!(
            "invalid {flag} {spec:?}: expected 3 comma-separated values"
        ));
    }
    let mut out = [0.0f64; 3];
    for (dst, raw) in out.iter_mut().zip(parts.iter()) {
        let v: f64 = raw
            .trim()
            .parse()
            .map_err(|_| format!("invalid number {raw:?} in {flag} {spec:?}"))?;
        if !v.is_finite() {
            return Err(format!("non-finite number in {flag} {spec:?}"));
        }
        *dst = v;
    }
    Ok((bone.to_owned(), out))
}

fn insert_csv_names(set: &mut FxHashSet<String>, raw: &str) {
    for tok in raw.split(',') {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            set.insert(trimmed.to_owned());
        }
    }
}

fn is_video_output_path(path: &Path) -> bool {
    if path == Path::new("-") {
        return true;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("mp4")
                || ext.eq_ignore_ascii_case("webm")
                || ext.eq_ignore_ascii_case("raw")
        })
}

fn run_preview_weapon(args: &[String], subcmd: &str) -> ExitCode {
    let mut geo_path: Option<PathBuf> = None;
    let mut geo_name: Option<String> = None;
    let mut tex_path: Option<PathBuf> = None;
    let mut emissive_tex_path: Option<PathBuf> = None;
    let mut attach_specs: Vec<String> = Vec::new();
    let mut anim_path: Option<PathBuf> = None;
    let mut default_anim_path: Option<PathBuf> = None;
    let mut gun_data_path: Option<PathBuf> = None;
    let mut scenario_path: Option<PathBuf> = None;
    let mut scenario_sheet = false;
    let mut ammo_override: Option<u32> = None;
    let mut bullet_in_barrel_override: Option<bool> = None;
    let mut extended_mag_level: u8 = 0;
    let mut can_slide_override: Option<bool> = None;
    let mut stance_override: Option<VanillaStance> = None;
    let mut disable_tacz_rules = false;
    let mut clip_name: Option<String> = None;
    let mut base_anim_name: Option<String> = None;
    let mut force_additive = false;
    let mut hands = false;
    let mut char_args = CharacterCliArgs::default();
    let mut fov_override: Option<f64> = None;
    let mut player_anim_path: Option<PathBuf> = None;
    let mut player_clip_name: Option<String> = None;
    let mut tp_scale: f64 = 0.75;
    let mut overrides = BedrockPoseOverrides::default();
    let mut emissive_bones: FxHashSet<String> = FxHashSet::default();
    let mut camera_bone: Option<String> = None;
    let mut passengers: Vec<PassengerSpec> = Vec::new();
    let mut floor = false;
    let mut scale_ref = false;
    let mut list_clips = false;
    let mut sheet = false;
    let mut filmstrip: Option<usize> = None;
    let mut fps: Option<u32> = None;
    let mut turntable: Option<f64> = None;
    let mut turntable_flag = false;
    let mut duration_override: Option<f64> = None;
    let mut time_s: Option<f64> = None;
    let mut view: Option<WeaponView> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut ssaa: Option<u32> = None;
    let mut bg = BgMode::Dark;
    let mut out_path: Option<PathBuf> = None;
    let mut bench = false;

    let mut i = 0;
    while i < args.len() {
        if char_args.try_consume(args, &mut i) {
            continue;
        }
        let key = args[i].as_str();
        match key {
            "--list-clips" => {
                list_clips = true;
                i += 1;
                continue;
            }
            "--sheet" => {
                sheet = true;
                i += 1;
                continue;
            }
            "--bench" => {
                bench = true;
                i += 1;
                continue;
            }
            "--hands" => {
                hands = true;
                i += 1;
                continue;
            }
            "--bullet-in-barrel" => {
                bullet_in_barrel_override = Some(true);
                i += 1;
                continue;
            }
            "--no-bullet-in-barrel" => {
                bullet_in_barrel_override = Some(false);
                i += 1;
                continue;
            }
            "--can-slide" => {
                can_slide_override = Some(true);
                i += 1;
                continue;
            }
            "--no-can-slide" => {
                can_slide_override = Some(false);
                i += 1;
                continue;
            }
            "--scenario-sheet" => {
                scenario_sheet = true;
                i += 1;
                continue;
            }
            "--no-tacz-rules" => {
                disable_tacz_rules = true;
                i += 1;
                continue;
            }
            "--additive" => {
                force_additive = true;
                i += 1;
                continue;
            }
            "--floor" => {
                floor = true;
                i += 1;
                continue;
            }
            "--scale-ref" => {
                scale_ref = true;
                i += 1;
                continue;
            }
            "--transparent" => {
                bg = BgMode::Transparent;
                i += 1;
                continue;
            }
            "--turntable" => {
                turntable_flag = true;
                if let Some(next_tok) = args.get(i + 1)
                    && !next_tok.starts_with('-')
                    && let Ok(secs) = next_tok.parse::<f64>()
                {
                    turntable = Some(secs);
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            _ => {}
        }
        let next = args.get(i + 1).map(String::as_str);
        match (key, next) {
            ("--geo", Some(v)) => geo_path = Some(PathBuf::from(v)),
            ("--geo-name", Some(v)) => geo_name = Some(v.to_owned()),
            ("--texture", Some(v)) => tex_path = Some(PathBuf::from(v)),
            ("--emissive-texture", Some(v)) => emissive_tex_path = Some(PathBuf::from(v)),
            ("--attach", Some(v)) => attach_specs.push(v.to_owned()),
            ("--anim", Some(v)) => anim_path = Some(PathBuf::from(v)),
            ("--default-anim", Some(v)) => default_anim_path = Some(PathBuf::from(v)),
            ("--gun-data", Some(v)) => gun_data_path = Some(PathBuf::from(v)),
            ("--scenario", Some(v)) => scenario_path = Some(PathBuf::from(v)),
            ("--ammo", Some(v)) => ammo_override = Some(parse_or_exit("--ammo", v)),
            ("--extended-mag", Some(v)) => {
                extended_mag_level = parse_or_exit::<u8>("--extended-mag", v).min(3);
            }
            ("--stance", Some(v)) => match VanillaStance::parse(v) {
                Ok(st) => stance_override = Some(st),
                Err(e) => {
                    eprintln!("mc-render {subcmd}: {e}");
                    return ExitCode::from(2);
                }
            },
            ("--clip", Some(v)) => clip_name = Some(v.to_owned()),
            ("--base-anim", Some(v)) => base_anim_name = Some(v.to_owned()),
            ("--fov", Some(v)) => fov_override = Some(parse_or_exit("--fov", v)),
            ("--player-anim", Some(v)) => player_anim_path = Some(PathBuf::from(v)),
            ("--player-clip", Some(v)) => player_clip_name = Some(v.to_owned()),
            ("--hide-bones", Some(v)) => insert_csv_names(&mut overrides.hide_bones, v),
            ("--show-bones", Some(v)) => insert_csv_names(&mut overrides.show_bones, v),
            ("--emissive-bones", Some(v)) => insert_csv_names(&mut emissive_bones, v),
            ("--camera-bone", Some(v)) => camera_bone = Some(v.to_owned()),
            ("--bone-rot", Some(v)) => match parse_bone_vec3_spec("--bone-rot", v) {
                Ok((b, rot)) => {
                    overrides.bone_rot.insert(b, rot);
                }
                Err(e) => {
                    eprintln!("mc-render {subcmd}: {e}");
                    return ExitCode::from(2);
                }
            },
            ("--bone-pos", Some(v)) => match parse_bone_vec3_spec("--bone-pos", v) {
                Ok((b, pos)) => {
                    overrides.bone_pos.insert(b, pos);
                }
                Err(e) => {
                    eprintln!("mc-render {subcmd}: {e}");
                    return ExitCode::from(2);
                }
            },
            ("--passenger", Some(v)) => match parse_passenger_spec(v) {
                Ok(spec) => passengers.push(spec),
                Err(e) => {
                    eprintln!("mc-render {subcmd}: {e}");
                    return ExitCode::from(2);
                }
            },
            ("--tp-scale", Some(v)) => {
                let s: f64 = parse_or_exit("--tp-scale", v);
                if !s.is_finite() || s <= 0.0 {
                    eprintln!("mc-render {subcmd}: --tp-scale must be positive");
                    return ExitCode::from(2);
                }
                tp_scale = s;
            }
            ("--filmstrip", Some(v)) => filmstrip = Some(parse_or_exit("--filmstrip", v)),
            ("--fps", Some(v)) => fps = Some(parse_or_exit::<u32>("--fps", v).clamp(1, 120)),
            ("--duration", Some(v)) => duration_override = Some(parse_or_exit("--duration", v)),
            ("--time", Some(v)) => time_s = Some(parse_or_exit("--time", v)),
            ("--view", Some(v)) => match WeaponView::parse(v) {
                Ok(wv) => view = Some(wv),
                Err(e) => {
                    eprintln!("mc-render {subcmd}: {e}");
                    return ExitCode::from(2);
                }
            },
            ("--width", Some(v)) => width = Some(parse_or_exit("--width", v)),
            ("--height", Some(v)) => height = Some(parse_or_exit("--height", v)),
            ("--ssaa", Some(v)) => ssaa = Some(parse_or_exit::<u32>("--ssaa", v).clamp(1, 2)),
            ("--bg", Some("dark")) => bg = BgMode::Dark,
            ("--bg", Some("light")) => bg = BgMode::Light,
            ("--bg", Some("transparent")) => bg = BgMode::Transparent,
            ("--out" | "-o", Some(v)) => out_path = Some(PathBuf::from(v)),
            _ => {
                eprintln!("mc-render {subcmd}: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    let mut anim_set = if let Some(ref apath) = anim_path {
        let bytes = match std::fs::read(apath) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("mc-render {subcmd}: read {}: {err}", apath.display());
                return ExitCode::FAILURE;
            }
        };
        match BedrockAnimationSet::parse(&bytes) {
            Ok(set) => Some(set),
            Err(err) => {
                eprintln!("mc-render {subcmd}: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    if let Some(ref def_path) = default_anim_path {
        let bytes = match std::fs::read(def_path) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("mc-render {subcmd}: read {}: {err}", def_path.display());
                return ExitCode::FAILURE;
            }
        };
        let def_set = match BedrockAnimationSet::parse(&bytes) {
            Ok(set) => set,
            Err(err) => {
                eprintln!("mc-render {subcmd}: {err}");
                return ExitCode::FAILURE;
            }
        };
        anim_set = Some(match anim_set {
            Some(primary) => merge_default_animations(&primary, &def_set),
            None => def_set,
        });
    }

    let player_anim_set = if let Some(ref ppath) = player_anim_path {
        let bytes = match std::fs::read(ppath) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("mc-render {subcmd}: read {}: {err}", ppath.display());
                return ExitCode::FAILURE;
            }
        };
        match PlayerAnimationSet::parse(&bytes) {
            Ok(set) => Some(set),
            Err(err) => {
                eprintln!("mc-render {subcmd}: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    if list_clips {
        if anim_set.is_none() && player_anim_set.is_none() {
            eprintln!("mc-render {subcmd}: --list-clips requires --anim or --player-anim");
            return ExitCode::from(2);
        }
        if let Some(ref set) = anim_set {
            for clip in set.clips.values() {
                println!(
                    "{}\t{:.3}s\tloop={}\tbones={}",
                    clip.name,
                    clip.length,
                    clip.looped,
                    clip.bones.len()
                );
            }
        }
        if let Some(ref pset) = player_anim_set {
            for clip in pset.clips.values() {
                println!(
                    "player:{}\t{:.3}s\tloop={}\tbones={}",
                    clip.name,
                    clip.length,
                    clip.looped,
                    clip.bones.len()
                );
            }
        }
        return ExitCode::SUCCESS;
    }

    let Some(geo_file) = geo_path else {
        eprintln!("mc-render {subcmd}: --geo <model.geo.json> is required");
        return ExitCode::from(2);
    };
    let Some(tex_file) = tex_path else {
        eprintln!("mc-render {subcmd}: --texture <tex.png> is required");
        return ExitCode::from(2);
    };
    let Some(out) = out_path else {
        eprintln!("mc-render {subcmd}: --out <path> is required");
        return ExitCode::from(2);
    };

    let geo_bytes = match std::fs::read(&geo_file) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("mc-render {subcmd}: read {}: {err}", geo_file.display());
            return ExitCode::FAILURE;
        }
    };
    let model = match BedrockModel::parse(&geo_bytes, geo_name.as_deref()) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("mc-render {subcmd}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let texture = match load_texture_file(&tex_file) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("mc-render {subcmd}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let emissive_texture = if let Some(ref em_file) = emissive_tex_path {
        match load_texture_file(em_file) {
            Ok(t) => Some(t),
            Err(err) => {
                eprintln!("mc-render {subcmd}: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let appearance = match char_args.load() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("mc-render {subcmd}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut attachments = Vec::with_capacity(attach_specs.len());
    for spec in &attach_specs {
        match load_attachment(spec) {
            Ok(worn) => {
                overrides
                    .show_bones
                    .extend(worn.display().and_then(|display| display.adapter.clone()));
                attachments.push(worn);
            }
            Err(err) => {
                eprintln!("mc-render {subcmd}: {err}");
                return ExitCode::from(2);
            }
        }
    }

    let base_clip = if let Some(ref bname) = base_anim_name {
        let Some(ref set) = anim_set else {
            eprintln!("mc-render {subcmd}: --base-anim requires --anim");
            return ExitCode::from(2);
        };
        match set.clips.get(bname) {
            Some(c) => Some(c),
            None => {
                eprintln!(
                    "mc-render {subcmd}: base clip {bname:?} not found; the file has: {}",
                    known_names(set.clips.keys())
                );
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let overlay_clip = if let Some(ref cname) = clip_name {
        let Some(ref set) = anim_set else {
            eprintln!("mc-render {subcmd}: --clip requires --anim");
            return ExitCode::from(2);
        };
        match set.clips.get(cname) {
            Some(c) => Some(c),
            None => {
                eprintln!(
                    "mc-render {subcmd}: clip {cname:?} not found; the file has: {}",
                    known_names(set.clips.keys())
                );
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let (player_clip, player_lower_clip) = if let Some(ref pset) = player_anim_set {
        let primary = match pset.resolve_clip(player_clip_name.as_deref()) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("mc-render {subcmd}: {err}");
                return ExitCode::FAILURE;
            }
        };
        let lower = pset.lower_fallback_for(primary);
        (primary, lower)
    } else {
        if player_clip_name.is_some() {
            eprintln!("mc-render {subcmd}: --player-clip requires --player-anim");
            return ExitCode::from(2);
        }
        (None, None)
    };

    let additive = force_additive
        || (base_clip.is_some() && clip_name.as_deref().is_some_and(is_default_additive_clip));

    let mut gun_data = if let Some(ref gd_path) = gun_data_path {
        let bytes = match std::fs::read(gd_path) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("mc-render {subcmd}: read {}: {err}", gd_path.display());
                return ExitCode::FAILURE;
            }
        };
        match GunDataParams::parse(&bytes) {
            Ok(gd) => Some(gd),
            Err(err) => {
                eprintln!("mc-render {subcmd}: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    if let Some(cs) = can_slide_override {
        gun_data
            .get_or_insert_with(GunDataParams::default)
            .can_slide = cs;
    }

    let has_explicit_gun_flags = ammo_override.is_some()
        || bullet_in_barrel_override.is_some()
        || extended_mag_level > 0
        || gun_data.is_some()
        || scenario_path.is_some();
    let use_tacz_rules =
        !disable_tacz_rules && (subcmd == "preview-weapon" || has_explicit_gun_flags);
    let gun_state = if use_tacz_rules {
        let ammo = ammo_override.unwrap_or_else(|| gun_data.as_ref().map_or(1, |g| g.ammo_amount));
        let has_bib = bullet_in_barrel_override.unwrap_or(false);
        let mut gs = GunState {
            ammo,
            has_bullet_in_barrel: has_bib,
            extended_mag_level,
            ..GunState::default()
        };
        for worn in &attachments {
            gs.wear(&worn.target, worn.display());
        }
        Some(gs)
    } else {
        None
    };

    let scenario = if let Some(ref sc_path) = scenario_path {
        let bytes = match std::fs::read(sc_path) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("mc-render {subcmd}: read {}: {err}", sc_path.display());
                return ExitCode::FAILURE;
            }
        };
        let mut sc = match WeaponScenario::parse(&bytes, gun_data.as_ref()) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("mc-render {subcmd}: {err}");
                return ExitCode::FAILURE;
            }
        };
        if let Some(cs) = can_slide_override {
            sc.gun_data.can_slide = cs;
        }
        if let Some(a) = ammo_override {
            sc.initial_ammo = a;
        }
        if let Some(bib) = bullet_in_barrel_override {
            sc.has_bullet_in_barrel = bib;
        }
        if extended_mag_level > 0 {
            sc.extended_mag_level = extended_mag_level;
        }
        let empty_fp = BedrockAnimationSet::default();
        let fp_ref = anim_set.as_ref().unwrap_or(&empty_fp);
        let timeline = ScenarioTimeline::simulate(
            &sc,
            gun_state.unwrap_or_default(),
            fp_ref,
            player_anim_set.as_ref(),
        );
        Some(Arc::new(timeline))
    } else {
        None
    };

    let skin = appearance.skin.clone();
    let cfg = WeaponRenderConfig {
        base_clip,
        overlay_clip,
        additive,
        hands,
        skin,
        fov: fov_override,
        player_clip,
        player_lower_clip,
        tp_scale,
        overrides,
        emissive_bones,
        emissive_texture,
        camera_bone,
        passengers,
        floor,
        scale_ref,
        appearance,
        gun_state,
        stance: stance_override,
        scenario: scenario.clone(),
        duration: duration_override,
    };

    let assembly = WeaponAssembly {
        model,
        texture,
        attachments,
    };

    if turntable_flag && turntable.is_none() {
        let clip_dur = cfg.effective_duration();
        turntable = Some(duration_override.unwrap_or(if clip_dur > 1e-6 { clip_dur } else { 3.0 }));
    } else if let Some(dur) = duration_override
        && turntable.is_some()
    {
        turntable = Some(dur);
    }

    let is_video = fps.is_some() || turntable.is_some() || is_video_output_path(&out);
    if let Some(ref timeline) = scenario
        && (scenario_sheet || (!is_video && filmstrip.is_none() && time_s.is_none() && !sheet))
    {
        let wview = view.unwrap_or(WeaponView::FirstPerson);
        let default_w = if wview == WeaponView::Fp3p { 640 } else { 480 };
        let default_h = if wview == WeaponView::Fp3p { 180 } else { 320 };
        let tile_w = width.unwrap_or(default_w);
        let tile_h = height.unwrap_or(default_h);
        let aa = ssaa.unwrap_or(2);
        let t0 = Instant::now();
        let (out_w, out_h, pixels, is_rgba) =
            render_weapon_scenario_sheet(&assembly, &cfg, timeline, wview, tile_w, tile_h, aa, bg);
        if let Err(err) = write_image_output(&out, out_w, out_h, &pixels, is_rgba) {
            eprintln!("mc-render {subcmd}: {err}");
            return ExitCode::FAILURE;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if bench {
            print_bench(&BenchMetrics {
                cube_count: assembly.total_cubes(),
                quad_count: assembly.total_quads(),
                width: out_w,
                height: out_h,
                ssaa: aa,
                fps: 0,
                frames: timeline.steps.len(),
                total_ms: elapsed_ms,
                ms_per_frame: elapsed_ms / timeline.steps.len().max(1) as f64,
                effective_fps: timeline.steps.len().max(1) as f64 / (elapsed_ms / 1000.0).max(1e-9),
                peak_rss_kb: peak_rss_kb(),
            });
        }
        return ExitCode::SUCCESS;
    }

    if let Some(count) = filmstrip {
        if !cfg.has_any_clip() {
            eprintln!(
                "mc-render {subcmd}: --filmstrip requires --anim/--clip, --base-anim, --player-anim, or --scenario"
            );
            return ExitCode::from(2);
        }
        let wview = view.unwrap_or(WeaponView::IsoFl);
        let default_w = if wview == WeaponView::Fp3p { 640 } else { 480 };
        let default_h = if wview == WeaponView::Fp3p { 180 } else { 320 };
        let tile_w = width.unwrap_or(default_w);
        let tile_h = height.unwrap_or(default_h);
        let aa = ssaa.unwrap_or(2);
        let t0 = Instant::now();
        let (out_w, out_h, pixels, is_rgba) = render_weapon_filmstrip_with_config(
            &assembly, &cfg, count, wview, tile_w, tile_h, aa, bg,
        );
        if let Err(err) = write_image_output(&out, out_w, out_h, &pixels, is_rgba) {
            eprintln!("mc-render {subcmd}: {err}");
            return ExitCode::FAILURE;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if bench {
            print_bench(&BenchMetrics {
                cube_count: assembly.total_cubes(),
                quad_count: assembly.total_quads(),
                width: out_w,
                height: out_h,
                ssaa: aa,
                fps: 0,
                frames: count,
                total_ms: elapsed_ms,
                ms_per_frame: elapsed_ms / count.max(1) as f64,
                effective_fps: count.max(1) as f64 / (elapsed_ms / 1000.0).max(1e-9),
                peak_rss_kb: peak_rss_kb(),
            });
        }
        return ExitCode::SUCCESS;
    }

    if is_video && !sheet {
        let target_fps = fps.unwrap_or(30);
        let wview = view.unwrap_or(WeaponView::IsoFl);
        let default_w = if wview == WeaponView::Fp3p { 1280 } else { 960 };
        let default_h = if wview == WeaponView::Fp3p { 360 } else { 540 };
        let w = width.unwrap_or(default_w);
        let h = height.unwrap_or(default_h);
        let aa = ssaa.unwrap_or(1);
        match render_weapon_video_with_config(
            &assembly, &cfg, turntable, wview, w, h, target_fps, aa, bg, &out,
        ) {
            Ok(metrics) => {
                if bench {
                    print_bench(&metrics);
                } else {
                    eprintln!(
                        "rendered {} ({}x{}, {} frames @ {}fps, ssaa={}x) in {:.1}ms ({:.1} eff fps)",
                        out.display(),
                        metrics.width,
                        metrics.height,
                        metrics.frames,
                        metrics.fps,
                        metrics.ssaa,
                        metrics.total_ms,
                        metrics.effective_fps
                    );
                }
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("mc-render {subcmd}: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let is_single = !sheet && (time_s.is_some() || view.is_some());
    if is_single {
        let wview = view.unwrap_or(WeaponView::IsoFl);
        let default_w = if wview == WeaponView::Fp3p { 1280 } else { 960 };
        let default_h = if wview == WeaponView::Fp3p { 360 } else { 540 };
        let w = width.unwrap_or(default_w);
        let h = height.unwrap_or(default_h);
        let aa = ssaa.unwrap_or(2);
        let t = time_s.unwrap_or(0.0);
        let player_assets = cfg.build_player_assets();
        let bounds = assembly.framing_bounds_at_config(&cfg, &player_assets, t);
        let tp_bounds = if cfg.shows_person(wview) {
            assembly.thirdperson_bounds(&cfg, &player_assets.rig, cfg.effective_duration())
        } else {
            bounds
        };
        let t0 = Instant::now();
        let mut scratch = ViewScratch::new(w, h, aa, bg, wview);
        let mut pixels = Vec::new();
        let is_rgba = bg == BgMode::Transparent;
        if is_rgba {
            MeshRenderer::render_view_rgba(
                &assembly,
                &cfg,
                &player_assets,
                wview,
                t,
                bounds,
                tp_bounds,
                None,
                w,
                h,
                &mut scratch,
                &mut pixels,
            );
        } else {
            MeshRenderer::render_view_rgb(
                &assembly,
                &cfg,
                &player_assets,
                wview,
                t,
                bounds,
                tp_bounds,
                None,
                w,
                h,
                &mut scratch,
                &mut pixels,
            );
        }
        if let Err(err) = write_image_output(&out, w, h, &pixels, is_rgba) {
            eprintln!("mc-render {subcmd}: {err}");
            return ExitCode::FAILURE;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if bench {
            print_bench(&BenchMetrics {
                cube_count: assembly.total_cubes(),
                quad_count: assembly.total_quads(),
                width: w,
                height: h,
                ssaa: aa,
                fps: 0,
                frames: 1,
                total_ms: elapsed_ms,
                ms_per_frame: elapsed_ms,
                effective_fps: 1000.0 / elapsed_ms.max(1e-6),
                peak_rss_kb: peak_rss_kb(),
            });
        }
        return ExitCode::SUCCESS;
    }

    let tile_w = width.unwrap_or(480);
    let tile_h = height.unwrap_or(360);
    let aa = ssaa.unwrap_or(2);
    let t = time_s.unwrap_or(0.0);
    let t0 = Instant::now();
    let (out_w, out_h, pixels, is_rgba) =
        render_weapon_contact_sheet_with_config(&assembly, &cfg, t, tile_w, tile_h, aa, bg);
    if let Err(err) = write_image_output(&out, out_w, out_h, &pixels, is_rgba) {
        eprintln!("mc-render {subcmd}: {err}");
        return ExitCode::FAILURE;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if bench {
        print_bench(&BenchMetrics {
            cube_count: assembly.total_cubes(),
            quad_count: assembly.total_quads(),
            width: out_w,
            height: out_h,
            ssaa: aa,
            fps: 0,
            frames: 6,
            total_ms: elapsed_ms,
            ms_per_frame: elapsed_ms / 6.0,
            effective_fps: 6000.0 / elapsed_ms.max(1e-6),
            peak_rss_kb: peak_rss_kb(),
        });
    }
    ExitCode::SUCCESS
}

fn run_preview_character(args: &[String]) -> ExitCode {
    let mut char_args = CharacterCliArgs::default();
    let mut player_anim_path: Option<PathBuf> = None;
    let mut player_clip_name: Option<String> = None;
    let mut time_s: f64 = 0.0;
    let mut view: Option<CharacterView> = None;
    let mut turntable_flag = false;
    let mut duration: Option<f64> = None;
    let mut fps: Option<u32> = None;
    let mut fov: Option<f64> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut ssaa: Option<u32> = None;
    let mut floor_opt: Option<bool> = None;
    let mut bg = BgMode::Dark;
    let mut out_path: Option<PathBuf> = None;
    let mut bench = false;

    let mut i = 0;
    while i < args.len() {
        if char_args.try_consume(args, &mut i) {
            continue;
        }
        let key = args[i].as_str();
        match key {
            "--floor" => {
                floor_opt = Some(true);
                i += 1;
                continue;
            }
            "--no-floor" => {
                floor_opt = Some(false);
                i += 1;
                continue;
            }
            "--transparent" => {
                bg = BgMode::Transparent;
                i += 1;
                continue;
            }
            "--bench" => {
                bench = true;
                i += 1;
                continue;
            }
            "--turntable" => {
                turntable_flag = true;
                if let Some(next_tok) = args.get(i + 1)
                    && !next_tok.starts_with('-')
                    && let Ok(secs) = next_tok.parse::<f64>()
                {
                    duration = Some(secs);
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            _ => {}
        }
        let next = args.get(i + 1).map(String::as_str);
        match (key, next) {
            ("--player-anim", Some(v)) => player_anim_path = Some(PathBuf::from(v)),
            ("--player-clip", Some(v)) => player_clip_name = Some(v.to_owned()),
            ("--time", Some(v)) => time_s = parse_or_exit("--time", v),
            ("--view", Some(v)) => match CharacterView::parse(v) {
                Ok(cv) => view = Some(cv),
                Err(e) => {
                    eprintln!("mc-render preview-character: {e}");
                    return ExitCode::from(2);
                }
            },
            ("--fps", Some(v)) => fps = Some(parse_or_exit::<u32>("--fps", v).clamp(1, 120)),
            ("--duration", Some(v)) => duration = Some(parse_or_exit("--duration", v)),
            ("--fov", Some(v)) => fov = Some(parse_or_exit("--fov", v)),
            ("--width", Some(v)) => width = Some(parse_or_exit("--width", v)),
            ("--height", Some(v)) => height = Some(parse_or_exit("--height", v)),
            ("--ssaa", Some(v)) => ssaa = Some(parse_or_exit::<u32>("--ssaa", v).clamp(1, 2)),
            ("--bg", Some("dark")) => bg = BgMode::Dark,
            ("--bg", Some("light")) => bg = BgMode::Light,
            ("--bg", Some("transparent")) => bg = BgMode::Transparent,
            ("--out" | "-o", Some(v)) => out_path = Some(PathBuf::from(v)),
            _ => {
                eprintln!("mc-render preview-character: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    let Some(out) = out_path else {
        eprintln!("mc-render preview-character: --out <path> is required");
        return ExitCode::from(2);
    };

    let appearance = match char_args.load() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("mc-render preview-character: {err}");
            return ExitCode::FAILURE;
        }
    };

    let player_anim_set = if let Some(ref ppath) = player_anim_path {
        let bytes = match std::fs::read(ppath) {
            Ok(b) => b,
            Err(err) => {
                eprintln!(
                    "mc-render preview-character: read {}: {err}",
                    ppath.display()
                );
                return ExitCode::FAILURE;
            }
        };
        match PlayerAnimationSet::parse(&bytes) {
            Ok(set) => Some(set),
            Err(err) => {
                eprintln!("mc-render preview-character: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let (player_clip, player_lower_clip) = if let Some(ref pset) = player_anim_set {
        let primary = match pset.resolve_clip(player_clip_name.as_deref()) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("mc-render preview-character: {err}");
                return ExitCode::FAILURE;
            }
        };
        let lower = pset.lower_fallback_for(primary);
        (primary, lower)
    } else {
        if player_clip_name.is_some() {
            eprintln!("mc-render preview-character: --player-clip requires --player-anim");
            return ExitCode::from(2);
        }
        (None, None)
    };

    let resolved_view = view.unwrap_or(CharacterView::Sheet);
    let is_video = turntable_flag
        || resolved_view == CharacterView::Turntable
        || fps.is_some()
        || is_video_output_path(&out);
    let default_floor =
        bg != BgMode::Transparent && (resolved_view == CharacterView::Sheet || is_video);
    let floor = floor_opt.unwrap_or(default_floor);

    let cfg = CharacterRenderConfig {
        appearance,
        player_clip,
        player_lower_clip,
        floor,
        fov,
    };

    if is_video {
        let target_fps = fps.unwrap_or(30);
        let w = width.unwrap_or(640);
        let h = height.unwrap_or(640);
        let aa = ssaa.unwrap_or(1);
        let v = if resolved_view == CharacterView::Sheet {
            CharacterView::Front
        } else {
            resolved_view
        };
        match render_character_video(
            &cfg,
            v,
            turntable_flag || resolved_view == CharacterView::Turntable,
            duration,
            w,
            h,
            target_fps,
            aa,
            bg,
            &out,
        ) {
            Ok(metrics) => {
                if bench {
                    print_bench(&metrics);
                } else {
                    eprintln!(
                        "rendered {} ({}x{}, {} frames @ {}fps, ssaa={}x) in {:.1}ms ({:.1} eff fps)",
                        out.display(),
                        metrics.width,
                        metrics.height,
                        metrics.frames,
                        metrics.fps,
                        metrics.ssaa,
                        metrics.total_ms,
                        metrics.effective_fps
                    );
                }
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("mc-render preview-character: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let t0 = Instant::now();
    let (out_w, out_h, pixels, is_rgba) = if resolved_view == CharacterView::Sheet {
        let tile_w = width.unwrap_or(360);
        let tile_h = height.unwrap_or(480);
        let aa = ssaa.unwrap_or(2);
        render_character_sheet(&cfg, time_s, tile_w, tile_h, aa, bg)
    } else {
        let w = width.unwrap_or(512);
        let h = height.unwrap_or(640);
        let aa = ssaa.unwrap_or(2);
        render_character_single(&cfg, resolved_view, time_s, w, h, aa, bg)
    };
    match write_image_output(&out, out_w, out_h, &pixels, is_rgba) {
        Ok(bytes) => {
            eprintln!(
                "rendered {} ({}x{}, {} bytes) in {}ms",
                out.display(),
                out_w,
                out_h,
                bytes,
                t0.elapsed().as_millis()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("mc-render preview-character: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_preview_item(args: &[String]) -> ExitCode {
    let mut item_spec: Option<String> = None;
    let mut assets_path: Option<PathBuf> = None;
    let mut assets_dirs: Vec<PathBuf> = Vec::new();
    let mut tint_spec: Option<String> = None;
    let mut char_args = CharacterCliArgs::default();
    let mut player_anim_path: Option<PathBuf> = None;
    let mut player_clip_name: Option<String> = None;
    let mut time_s: f64 = 0.0;
    let mut view: Option<ItemView> = None;
    let mut turntable_flag = false;
    let mut duration: Option<f64> = None;
    let mut fps: Option<u32> = None;
    let mut fov: Option<f64> = None;
    let mut floor = false;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut ssaa: Option<u32> = None;
    let mut bg = BgMode::Dark;
    let mut out_path: Option<PathBuf> = None;
    let mut bench = false;

    let mut i = 0;
    while i < args.len() {
        if char_args.try_consume(args, &mut i) {
            continue;
        }
        let key = args[i].as_str();
        match key {
            "--floor" => {
                floor = true;
                i += 1;
                continue;
            }
            "--transparent" => {
                bg = BgMode::Transparent;
                i += 1;
                continue;
            }
            "--bench" => {
                bench = true;
                i += 1;
                continue;
            }
            "--turntable" => {
                turntable_flag = true;
                if let Some(next_tok) = args.get(i + 1)
                    && !next_tok.starts_with('-')
                    && let Ok(secs) = next_tok.parse::<f64>()
                {
                    duration = Some(secs);
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            _ => {}
        }
        let next = args.get(i + 1).map(String::as_str);
        match (key, next) {
            ("--item" | "--model", Some(v)) => item_spec = Some(v.to_owned()),
            ("--assets", Some(v)) => assets_path = Some(PathBuf::from(v)),
            ("--assets-dir", Some(v)) => assets_dirs.push(PathBuf::from(v)),
            ("--tint", Some(v)) => tint_spec = Some(v.to_owned()),
            ("--player-anim", Some(v)) => player_anim_path = Some(PathBuf::from(v)),
            ("--player-clip", Some(v)) => player_clip_name = Some(v.to_owned()),
            ("--time", Some(v)) => time_s = parse_or_exit("--time", v),
            ("--view", Some(v)) => match ItemView::parse(v) {
                Ok(iv) => view = Some(iv),
                Err(e) => {
                    eprintln!("mc-render preview-item: {e}");
                    return ExitCode::from(2);
                }
            },
            ("--fps", Some(v)) => fps = Some(parse_or_exit::<u32>("--fps", v).clamp(1, 120)),
            ("--duration", Some(v)) => duration = Some(parse_or_exit("--duration", v)),
            ("--fov", Some(v)) => fov = Some(parse_or_exit("--fov", v)),
            ("--width", Some(v)) => width = Some(parse_or_exit("--width", v)),
            ("--height", Some(v)) => height = Some(parse_or_exit("--height", v)),
            ("--ssaa", Some(v)) => ssaa = Some(parse_or_exit::<u32>("--ssaa", v).clamp(1, 2)),
            ("--bg", Some("dark")) => bg = BgMode::Dark,
            ("--bg", Some("light")) => bg = BgMode::Light,
            ("--bg", Some("transparent")) => bg = BgMode::Transparent,
            ("--out" | "-o", Some(v)) => out_path = Some(PathBuf::from(v)),
            _ => {
                eprintln!("mc-render preview-item: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    let Some(spec) = item_spec else {
        eprintln!("mc-render preview-item: --item <ns:id|model.json> is required");
        return ExitCode::from(2);
    };
    let Some(out) = out_path else {
        eprintln!("mc-render preview-item: --out <path> is required");
        return ExitCode::from(2);
    };

    let assets = match load_assets_optional(assets_path, &assets_dirs) {
        Ok(Some(a)) => a,
        Ok(None) => {
            eprintln!("mc-render preview-item: --assets-dir or --assets is required");
            return ExitCode::from(2);
        }
        Err(err) => {
            eprintln!("mc-render preview-item: {err}");
            return ExitCode::FAILURE;
        }
    };

    let baked_item = if Path::new(&spec).is_file() {
        let raw = match std::fs::read(&spec) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("mc-render preview-item: read {spec}: {err}");
                return ExitCode::FAILURE;
            }
        };
        match assets.resolve_item_json(&raw, &spec) {
            Ok(item) => item,
            Err(err) => {
                eprintln!("mc-render preview-item: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        match assets.resolve_item(&spec) {
            Some(item) => item,
            None => {
                eprintln!("mc-render preview-item: item model {spec:?} not found or empty");
                return ExitCode::FAILURE;
            }
        }
    };

    let tint_override = match &tint_spec {
        Some(t) => match parse_hex_tint(t) {
            Ok(rgb) => Some(rgb),
            Err(err) => {
                eprintln!("mc-render preview-item: {err}");
                return ExitCode::from(2);
            }
        },
        None => None,
    };

    let appearance = match char_args.load() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("mc-render preview-item: {err}");
            return ExitCode::FAILURE;
        }
    };

    let player_anim_set = if let Some(ref ppath) = player_anim_path {
        let bytes = match std::fs::read(ppath) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("mc-render preview-item: read {}: {err}", ppath.display());
                return ExitCode::FAILURE;
            }
        };
        match PlayerAnimationSet::parse(&bytes) {
            Ok(set) => Some(set),
            Err(err) => {
                eprintln!("mc-render preview-item: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let (player_clip, player_lower_clip) = if let Some(ref pset) = player_anim_set {
        let primary = match pset.resolve_clip(player_clip_name.as_deref()) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("mc-render preview-item: {err}");
                return ExitCode::FAILURE;
            }
        };
        let lower = pset.lower_fallback_for(primary);
        (primary, lower)
    } else {
        if player_clip_name.is_some() {
            eprintln!("mc-render preview-item: --player-clip requires --player-anim");
            return ExitCode::from(2);
        }
        (None, None)
    };

    let mesh = ItemRenderMesh::from_baked_item(baked_item, tint_override);
    let cfg = ItemRenderConfig {
        appearance,
        player_clip,
        player_lower_clip,
        fov,
        floor,
    };
    let resolved_view = view.unwrap_or(ItemView::Sheet);
    let is_video = turntable_flag || fps.is_some() || is_video_output_path(&out);

    if is_video {
        let target_fps = fps.unwrap_or(30);
        let default_w = if resolved_view == ItemView::Fp3p {
            1280
        } else {
            640
        };
        let default_h = if resolved_view == ItemView::Fp3p {
            360
        } else {
            640
        };
        let w = width.unwrap_or(default_w);
        let h = height.unwrap_or(default_h);
        let aa = ssaa.unwrap_or(1);
        match render_item_video(
            &mesh,
            &cfg,
            resolved_view,
            turntable_flag,
            duration,
            w,
            h,
            target_fps,
            aa,
            bg,
            &out,
        ) {
            Ok(metrics) => {
                if bench {
                    print_bench(&metrics);
                } else {
                    eprintln!(
                        "rendered {} ({}x{}, {} frames @ {}fps, ssaa={}x) in {:.1}ms ({:.1} eff fps)",
                        out.display(),
                        metrics.width,
                        metrics.height,
                        metrics.frames,
                        metrics.fps,
                        metrics.ssaa,
                        metrics.total_ms,
                        metrics.effective_fps
                    );
                }
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("mc-render preview-item: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let t0 = Instant::now();
    let (out_w, out_h, pixels, is_rgba) = if resolved_view == ItemView::Sheet {
        let tile_w = width.unwrap_or(384);
        let tile_h = height.unwrap_or(384);
        let aa = ssaa.unwrap_or(2);
        render_item_sheet(&mesh, &cfg, tile_w, tile_h, aa, bg)
    } else {
        let default_w = if resolved_view == ItemView::Fp3p {
            1280
        } else if resolved_view == ItemView::Gui {
            256
        } else {
            640
        };
        let default_h = if resolved_view == ItemView::Fp3p {
            360
        } else if resolved_view == ItemView::Gui {
            256
        } else {
            640
        };
        let w = width.unwrap_or(default_w);
        let h = height.unwrap_or(default_h);
        let aa = ssaa.unwrap_or(2);
        render_item_single(&mesh, &cfg, resolved_view, time_s, w, h, aa, bg)
    };
    match write_image_output(&out, out_w, out_h, &pixels, is_rgba) {
        Ok(bytes) => {
            eprintln!(
                "rendered {} ({}x{}, {} bytes) in {}ms",
                out.display(),
                out_w,
                out_h,
                bytes,
                t0.elapsed().as_millis()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("mc-render preview-item: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_preview_person(args: &[String]) -> ExitCode {
    let mut scene_path: Option<PathBuf> = None;
    let mut assets_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    for pair in args.chunks(2) {
        match pair {
            [key, value] if key == "--scene" => scene_path = Some(PathBuf::from(value)),
            [key, value] if key == "--assets" => assets_path = Some(PathBuf::from(value)),
            [key, value] if key == "--out" => out_path = Some(PathBuf::from(value)),
            [key, ..] => {
                eprintln!("mc-render preview-person: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
            [] => {}
        }
    }
    let (Some(scene_path), Some(out)) = (scene_path, out_path) else {
        eprintln!("mc-render preview-person: --scene <people.json> and --out <path> are required");
        return ExitCode::from(2);
    };
    let video = is_video_output_path(&out);
    let result = std::fs::read(&scene_path)
        .map_err(|err| format!("read {}: {err}", scene_path.display()))
        .and_then(|bytes| PersonScene::parse(&bytes))
        .and_then(|scene| {
            let people = People::load(&scene, resolve_assets_path(assets_path).as_deref())?;
            if video {
                people.write_video(&out)
            } else {
                people.write_image(&out)
            }
        });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("mc-render preview-person: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_check_flicker(args: &[String]) -> ExitCode {
    let mut scene_path: Option<PathBuf> = None;
    let mut geo: Option<PathBuf> = None;
    let mut texture: Option<PathBuf> = None;
    let mut item: Option<String> = None;
    let mut assets_path: Option<PathBuf> = None;
    let mut assets_dirs: Vec<PathBuf> = Vec::new();
    let mut out_path: Option<PathBuf> = None;
    let mut limits = [f64::INFINITY; 2];
    for pair in args.chunks(2) {
        match pair {
            [key, value] if key == "--scene" => scene_path = Some(PathBuf::from(value)),
            [key, value] if key == "--geo" => geo = Some(PathBuf::from(value)),
            [key, value] if key == "--texture" => texture = Some(PathBuf::from(value)),
            [key, value] if key == "--item" => item = Some(value.clone()),
            [key, value] if key == "--assets" => assets_path = Some(PathBuf::from(value)),
            [key, value] if key == "--assets-dir" => assets_dirs.push(PathBuf::from(value)),
            [key, value] if key == "--out" => out_path = Some(PathBuf::from(value)),
            [key, value] if key == "--max-flicker" => limits[0] = parse_or_exit(key, value),
            [key, value] if key == "--max-scope-flicker" => limits[1] = parse_or_exit(key, value),
            [key, ..] => {
                eprintln!("mc-render check-flicker: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
            [] => {}
        }
    }
    let vanilla = resolve_assets_path(assets_path);
    let checked = match (scene_path, geo, texture, item) {
        (Some(path), None, None, None) => std::fs::read(&path)
            .map_err(|err| format!("read {}: {err}", path.display()))
            .and_then(|bytes| PersonScene::parse(&bytes))
            .and_then(|mut scene| {
                scene.game_depth.get_or_insert_default();
                People::load(&scene, vanilla.as_deref())?.check_flicker()
            }),
        (None, Some(geo), Some(texture), None) => {
            let scale = 1.0;
            check_model_flicker(
                &Held::Gun {
                    geo,
                    texture,
                    scale,
                },
                vanilla.as_deref(),
            )
        }
        (None, None, None, Some(id)) => {
            let assets = assets_dirs;
            check_model_flicker(&Held::Item { id, assets }, vanilla.as_deref())
        }
        _ => {
            eprintln!(
                "mc-render check-flicker: one of --scene <people.json>, --geo <geo.json> with \
                 --texture <png>, or --item <ns:id> is required"
            );
            return ExitCode::from(2);
        }
    };
    let written = checked.and_then(|report| {
        if let Some(out) = out_path {
            report.write_marks(&out)?;
        }
        println!("{}", report.json());
        Ok(report)
    });
    match written {
        Ok(report) if report.eye > limits[0] || report.scope > limits[1] => {
            eprintln!(
                "mc-render check-flicker: {:.1} flickering pixels to the eye (limit {}), {:.1} \
                 through a scope (limit {})",
                report.eye, limits[0], report.scope, limits[1]
            );
            ExitCode::from(3)
        }
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("mc-render check-flicker: {err}");
            ExitCode::FAILURE
        }
    }
}

fn known_names<'a>(names: impl Iterator<Item = &'a String>) -> String {
    names.map(String::as_str).collect::<Vec<_>>().join(", ")
}

fn print_bench(metrics: &BenchMetrics) {
    if let Ok(json) = serde_json::to_string(metrics) {
        println!("{json}");
    }
}

fn parse_or_exit<T: std::str::FromStr>(flag: &str, val: &str) -> T {
    match val.parse::<T>() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("mc-render: invalid value for {flag}: {val:?}");
            std::process::exit(2);
        }
    }
}

fn print_usage() {
    eprintln!(
        "mc-render {} — headless Minecraft 1.21+ 3D world & studio asset renderer\n\
         \n\
         Usage:\n\
           mc-render [worker] [--assets <render-assets.zip>] [--assets-dir <dir>]...\n\
           mc-render render --world <map.zip|dir> --out <out.webp|out.png> [--assets <zip>] [--assets-dir <dir>]...\n\
               [--x 0 --y 72 --z 0 --yaw 0 --pitch 0 --fov 75 --width 1280 --height 720 --night-vision --panorama\n\
               --time-of-day 6000 --weather clear|rain|thunder]\n\
           mc-render preview-block --block <ns:id[k=v,...]> --out <out.png|webp|mp4|raw> [--variants] [--scale-ref]\n\
               [--assets <zip>] [--assets-dir <dir>]... [--backdrop studio|world] [--width 512 --height 512]\n\
               [--angle <yaw,pitch> | --turntable [frames] [--duration <sec>] --fps 30]\n\
           mc-render preview-scene --scene <blueprint.json> --out <out.png|webp|mp4|webm|raw> [--scale-ref]\n\
               [--assets <zip>] [--assets-dir <dir>]... [--backdrop studio|world] [--width 512 --height 512]\n\
               [--angle <yaw,pitch> | --turntable [frames] [--duration <sec>] --fps 30]\n\
           mc-render preview-character --out <out.png|webp|mp4|webm|raw>\n\
               [--skin <skin.png>] [--slim] [--hide-skin-outer] [--keep-skin-outer]\n\
               [--armor-layer1 <tex.png>] [--armor-layer2 <tex.png>] [--armor-tint <#rrggbb>]\n\
               [--wearable <geo.json>=<tex.png>]... [--player-anim <file>] [--player-clip <name>] [--time <sec>]\n\
               [--view sheet|front|back|side|left|right|front-3/4|rear-3/4|turntable|yaw,pitch]\n\
               [--turntable [sec]] [--fps <24..60>] [--duration <sec>] [--floor|--no-floor] [--transparent]\n\
               [--width <W> --height <H> --ssaa <1|2>]\n\
           mc-render preview-person --scene <people.json> --out <out.png|webp|mp4|webm|raw> [--assets <zip>]\n\
           mc-render check-flicker --scene <people.json> | --geo <model.geo.json> --texture <tex.png>\n\
               | --item <ns:id> [--assets-dir <dir>]... [--assets <zip>] [--out <marks.png|webp>]\n\
               [--max-flicker <pixels>] [--max-scope-flicker <pixels>]\n\
           mc-render preview-item --item <ns:id|model.json> --out <out.png|webp|mp4|webm|raw>\n\
               [--assets <zip>] [--assets-dir <dir>]... [--tint <#rrggbb>]\n\
               [--skin <skin.png>] [--slim] [--hide-skin-outer] [--keep-skin-outer]\n\
               [--armor-layer1 <tex.png>] [--armor-layer2 <tex.png>] [--armor-tint <#rrggbb>]\n\
               [--wearable <geo.json>=<tex.png>]... [--player-anim <file>] [--player-clip <name>]\n\
               [--view sheet|gui|firstperson|thirdperson|left|right|front|back|fp+3p|ground|fixed|head|yaw,pitch]\n\
               [--turntable [sec]] [--fps <24..60>] [--duration <sec>] [--transparent] [--width <W> --height <H> --ssaa <1|2>]\n\
           mc-render preview-weapon|preview-entity --geo <model.geo.json> --texture <tex.png> --out <out.png|webp|mp4|webm|raw|->\n\
               [--geo-name <id>] [--attach <bone>=<geo>:<tex>[:scale=1.0][:display=<display.json>][:zoom=<step>]]... [--anim <file.animation.json>]\n\
               [--default-anim <file.animation.json>] [--gun-data <file_data.json>] [--scenario <file.json>] [--scenario-sheet]\n\
               [--ammo <N>] [--bullet-in-barrel|--no-bullet-in-barrel] [--extended-mag <0..3>] [--can-slide|--no-can-slide] [--no-tacz-rules]\n\
               [--clip <name>] [--base-anim <clip>] [--additive] [--hands] [--fov <deg>]\n\
               [--skin <skin.png>] [--slim] [--hide-skin-outer] [--keep-skin-outer]\n\
               [--armor-layer1 <tex.png>] [--armor-layer2 <tex.png>] [--armor-tint <#rrggbb>]\n\
               [--wearable <geo.json>=<tex.png>]... [--player-anim <file>] [--player-clip <name>] [--stance stand|crouch|lie|ride] [--tp-scale <0.75>]\n\
               [--hide-bones <a,b>] [--show-bones <a,b>] [--bone-rot <bone>=<rx,ry,rz>] [--bone-pos <bone>=<dx,dy,dz>]\n\
               [--emissive-bones <a,b>] [--emissive-texture <tex.png>] [--camera-bone <name>]\n\
               [--passenger <bone>[:sit|stand]]... [--floor] [--scale-ref]\n\
               [--list-clips] [--sheet | --filmstrip <N> | --fps <24..60> | --turntable [sec] --duration <sec>] [--time <sec>]\n\
               [--view left|right|front|back|top|iso-fl|iso-br|ads|firstperson|thirdperson|fp+3p|ground|fixed|yaw,pitch]\n\
               [--width <W> --height <H> --ssaa <1|2> --bg dark|light|transparent --transparent --bench]",
        env!("CARGO_PKG_VERSION")
    );
}
