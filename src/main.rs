use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use mc_render::assets::{AssetPack, decode_png};
use mc_render::bedrock::{BedrockAnimationSet, BedrockModel, is_default_additive_clip};
use mc_render::player::{PlayerAnimationSet, load_player_skin};
use mc_render::preview::{
    BenchMetrics, BgMode, MeshRenderer, PlayerRenderAssets, SceneBlueprint, ViewScratch,
    WeaponAssembly, WeaponAttachment, WeaponRenderConfig, WeaponView, auto_frame_camera,
    build_block_preview_scene, build_scene_blueprint, parse_yaw_pitch, peak_rss_kb,
    render_scene_contact_sheet, render_scene_turntable, render_weapon_contact_sheet_with_config,
    render_weapon_filmstrip_with_config, render_weapon_video_with_config, write_image_output,
};
use mc_render::renderer::{
    Backdrop, Camera, render_panorama, render_png_env, render_rgb_with_backdrop,
};
use mc_render::sky::{Environment, Weather};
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
        Some("preview-weapon") => run_preview_weapon(&args[1..]),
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
            ("--turntable", Some(v)) => turntable = Some(parse_or_exit("--turntable", v)),
            ("--fps", Some(v)) => fps = parse_or_exit::<u32>("--fps", v).clamp(1, 120),
            _ => {
                eprintln!("mc-render preview-block: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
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
            ("--turntable", Some(v)) => turntable = Some(parse_or_exit("--turntable", v)),
            ("--fps", Some(v)) => fps = parse_or_exit::<u32>("--fps", v).clamp(1, 120),
            _ => {
                eprintln!("mc-render preview-scene: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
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
    let (scene, bounds) = match build_scene_blueprint(assets.as_ref(), &blueprint, scale_ref) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("mc-render preview-scene: {err}");
            return ExitCode::FAILURE;
        }
    };

    finish_scene_preview(
        "preview-scene",
        &scene,
        assets.as_ref(),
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
        if let Err(err) = render_scene_turntable(
            scene, assets, bounds, width, height, frames, fps, backdrop, out,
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
        let (norm, rgb) =
            render_rgb_with_backdrop(scene, assets, cam, Environment::default(), backdrop);
        (norm.width, norm.height, rgb)
    } else {
        render_scene_contact_sheet(scene, assets, bounds, width, height, backdrop)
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

fn parse_attach_spec(spec: &str) -> Result<(String, PathBuf, PathBuf, f64), String> {
    let Some((target, rest)) = spec.split_once('=') else {
        return Err(format!(
            "invalid --attach {spec:?}: expected <bone_or_locator>=<geo.json>:<tex.png>[:scale=1.0]"
        ));
    };
    let target = target.trim();
    if target.is_empty() {
        return Err(format!("empty attachment target in {spec:?}"));
    }
    let (paths_part, scale) = if let Some(idx) = rest.rfind(":scale=") {
        let scale_str = &rest[idx + ":scale=".len()..];
        let s: f64 = scale_str
            .parse()
            .map_err(|_| format!("invalid attachment scale {scale_str:?} in {spec:?}"))?;
        if !s.is_finite() || s <= 0.0 {
            return Err(format!("attachment scale must be positive in {spec:?}"));
        }
        (&rest[..idx], s)
    } else {
        (rest, 1.0)
    };
    let Some((geo_str, tex_str)) = paths_part.split_once(':') else {
        return Err(format!(
            "invalid --attach {spec:?}: expected <geo.json>:<tex.png>"
        ));
    };
    Ok((
        target.to_owned(),
        PathBuf::from(geo_str),
        PathBuf::from(tex_str),
        scale,
    ))
}

fn load_texture_file(path: &Path) -> Result<Arc<mc_render::assets::TexImage>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    decode_png(&bytes)
        .map(Arc::new)
        .ok_or_else(|| format!("invalid PNG texture: {}", path.display()))
}

fn run_preview_weapon(args: &[String]) -> ExitCode {
    let mut geo_path: Option<PathBuf> = None;
    let mut geo_name: Option<String> = None;
    let mut tex_path: Option<PathBuf> = None;
    let mut attach_specs: Vec<String> = Vec::new();
    let mut anim_path: Option<PathBuf> = None;
    let mut clip_name: Option<String> = None;
    let mut base_anim_name: Option<String> = None;
    let mut force_additive = false;
    let mut hands = false;
    let mut skin_path: Option<PathBuf> = None;
    let mut fov_override: Option<f64> = None;
    let mut player_anim_path: Option<PathBuf> = None;
    let mut player_clip_name: Option<String> = None;
    let mut tp_scale: f64 = 0.75;
    let mut list_clips = false;
    let mut sheet = false;
    let mut filmstrip: Option<usize> = None;
    let mut fps: Option<u32> = None;
    let mut turntable: Option<f64> = None;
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
            "--additive" => {
                force_additive = true;
                i += 1;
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
            ("--attach", Some(v)) => attach_specs.push(v.to_owned()),
            ("--anim", Some(v)) => anim_path = Some(PathBuf::from(v)),
            ("--clip", Some(v)) => clip_name = Some(v.to_owned()),
            ("--base-anim", Some(v)) => base_anim_name = Some(v.to_owned()),
            ("--skin", Some(v)) => skin_path = Some(PathBuf::from(v)),
            ("--fov", Some(v)) => fov_override = Some(parse_or_exit("--fov", v)),
            ("--player-anim", Some(v)) => player_anim_path = Some(PathBuf::from(v)),
            ("--player-clip", Some(v)) => player_clip_name = Some(v.to_owned()),
            ("--tp-scale", Some(v)) => {
                let s: f64 = parse_or_exit("--tp-scale", v);
                if !s.is_finite() || s <= 0.0 {
                    eprintln!("mc-render preview-weapon: --tp-scale must be positive");
                    return ExitCode::from(2);
                }
                tp_scale = s;
            }
            ("--filmstrip", Some(v)) => filmstrip = Some(parse_or_exit("--filmstrip", v)),
            ("--fps", Some(v)) => fps = Some(parse_or_exit::<u32>("--fps", v).clamp(1, 120)),
            ("--turntable", Some(v)) => turntable = Some(parse_or_exit("--turntable", v)),
            ("--time", Some(v)) => time_s = Some(parse_or_exit("--time", v)),
            ("--view", Some(v)) => match WeaponView::parse(v) {
                Ok(wv) => view = Some(wv),
                Err(e) => {
                    eprintln!("mc-render preview-weapon: {e}");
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
                eprintln!("mc-render preview-weapon: invalid or incomplete flag {key:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    let anim_set = if let Some(ref apath) = anim_path {
        let bytes = match std::fs::read(apath) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("mc-render preview-weapon: read {}: {err}", apath.display());
                return ExitCode::FAILURE;
            }
        };
        match BedrockAnimationSet::parse(&bytes) {
            Ok(set) => Some(set),
            Err(err) => {
                eprintln!("mc-render preview-weapon: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let player_anim_set = if let Some(ref ppath) = player_anim_path {
        let bytes = match std::fs::read(ppath) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("mc-render preview-weapon: read {}: {err}", ppath.display());
                return ExitCode::FAILURE;
            }
        };
        match PlayerAnimationSet::parse(&bytes) {
            Ok(set) => Some(set),
            Err(err) => {
                eprintln!("mc-render preview-weapon: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    if list_clips {
        if anim_set.is_none() && player_anim_set.is_none() {
            eprintln!("mc-render preview-weapon: --list-clips requires --anim or --player-anim");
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
        eprintln!("mc-render preview-weapon: --geo <model.geo.json> is required");
        return ExitCode::from(2);
    };
    let Some(tex_file) = tex_path else {
        eprintln!("mc-render preview-weapon: --texture <tex.png> is required");
        return ExitCode::from(2);
    };
    let Some(out) = out_path else {
        eprintln!("mc-render preview-weapon: --out <path> is required");
        return ExitCode::from(2);
    };

    let geo_bytes = match std::fs::read(&geo_file) {
        Ok(b) => b,
        Err(err) => {
            eprintln!(
                "mc-render preview-weapon: read {}: {err}",
                geo_file.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let model = match BedrockModel::parse(&geo_bytes, geo_name.as_deref()) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("mc-render preview-weapon: {err}");
            return ExitCode::FAILURE;
        }
    };
    let texture = match load_texture_file(&tex_file) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("mc-render preview-weapon: {err}");
            return ExitCode::FAILURE;
        }
    };
    let skin = if let Some(ref spath) = skin_path {
        match load_player_skin(spath) {
            Ok(s) => Some(s),
            Err(err) => {
                eprintln!("mc-render preview-weapon: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let mut attachments = Vec::with_capacity(attach_specs.len());
    for spec in &attach_specs {
        let (target, att_geo, att_tex, scale) = match parse_attach_spec(spec) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("mc-render preview-weapon: {err}");
                return ExitCode::from(2);
            }
        };
        let att_bytes = match std::fs::read(&att_geo) {
            Ok(b) => b,
            Err(err) => {
                eprintln!(
                    "mc-render preview-weapon: read {}: {err}",
                    att_geo.display()
                );
                return ExitCode::FAILURE;
            }
        };
        let att_model = match BedrockModel::parse(&att_bytes, None) {
            Ok(m) => m,
            Err(err) => {
                eprintln!(
                    "mc-render preview-weapon: attachment {}: {err}",
                    att_geo.display()
                );
                return ExitCode::FAILURE;
            }
        };
        let att_texture = match load_texture_file(&att_tex) {
            Ok(t) => t,
            Err(err) => {
                eprintln!("mc-render preview-weapon: {err}");
                return ExitCode::FAILURE;
            }
        };
        let anchor = att_model.mount_anchor(&target);
        attachments.push(WeaponAttachment {
            target,
            model: att_model,
            texture: att_texture,
            scale,
            anchor,
        });
    }

    let base_clip = if let Some(ref bname) = base_anim_name {
        let Some(ref set) = anim_set else {
            eprintln!("mc-render preview-weapon: --base-anim requires --anim");
            return ExitCode::from(2);
        };
        match set.clips.get(bname) {
            Some(c) => Some(c),
            None => {
                eprintln!("mc-render preview-weapon: base clip {bname:?} not found");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let overlay_clip = if let Some(ref cname) = clip_name {
        let Some(ref set) = anim_set else {
            eprintln!("mc-render preview-weapon: --clip requires --anim");
            return ExitCode::from(2);
        };
        match set.clips.get(cname) {
            Some(c) => Some(c),
            None => {
                eprintln!("mc-render preview-weapon: clip {cname:?} not found");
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
                eprintln!("mc-render preview-weapon: {err}");
                return ExitCode::FAILURE;
            }
        };
        let lower = pset.lower_fallback_for(primary);
        (primary, lower)
    } else {
        if player_clip_name.is_some() {
            eprintln!("mc-render preview-weapon: --player-clip requires --player-anim");
            return ExitCode::from(2);
        }
        (None, None)
    };

    let additive = force_additive
        || (base_clip.is_some() && clip_name.as_deref().is_some_and(is_default_additive_clip));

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
    };

    let assembly = WeaponAssembly {
        model,
        texture,
        attachments,
    };

    if let Some(count) = filmstrip {
        if !cfg.has_any_clip() {
            eprintln!(
                "mc-render preview-weapon: --filmstrip requires --anim/--clip, --base-anim, or --player-anim"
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
            eprintln!("mc-render preview-weapon: {err}");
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

    let is_video = fps.is_some() || turntable.is_some();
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
                eprintln!("mc-render preview-weapon: {err}");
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
        let bounds = assembly.bounds_at_config(&cfg, t);
        let player_assets = PlayerRenderAssets::from_skin(cfg.skin.clone());
        let tp_bounds = if matches!(wview, WeaponView::ThirdPerson | WeaponView::Fp3p) {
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
            eprintln!("mc-render preview-weapon: {err}");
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
        eprintln!("mc-render preview-weapon: {err}");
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
               [--angle <yaw,pitch> | --turntable <frames> --fps 30]\n\
           mc-render preview-scene --scene <blueprint.json> --out <out.png|webp|mp4|raw> [--scale-ref]\n\
               [--assets <zip>] [--assets-dir <dir>]... [--backdrop studio|world] [--width 512 --height 512]\n\
               [--angle <yaw,pitch> | --turntable <frames> --fps 30]\n\
           mc-render preview-weapon --geo <model.geo.json> --texture <tex.png> --out <out.png|webp|mp4|webm|raw|->\n\
               [--geo-name <id>] [--attach <bone>=<geo>:<tex>[:scale=1.0]]... [--anim <file.animation.json>]\n\
               [--clip <name>] [--base-anim <clip>] [--additive] [--hands] [--skin <skin.png>] [--fov <deg>]\n\
               [--player-anim <file.player_animation.json>] [--player-clip <name>] [--tp-scale <0.75>]\n\
               [--list-clips] [--sheet | --filmstrip <N> | --fps <24..60> | --turntable <sec>] [--time <sec>]\n\
               [--view left|right|front|back|top|iso-fl|iso-br|ads|firstperson|thirdperson|fp+3p|yaw,pitch]\n\
               [--width <W> --height <H> --ssaa <1|2> --bg dark|light|transparent --bench]",
        env!("CARGO_PKG_VERSION")
    );
}
