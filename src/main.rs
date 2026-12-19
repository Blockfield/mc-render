use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use mc_render::assets::AssetPack;
use mc_render::renderer::{Camera, render_panorama, render_png_env};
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

fn load_assets_optional(explicit: Option<PathBuf>) -> Result<Option<AssetPack>, String> {
    let Some(path) = resolve_assets_path(explicit) else {
        return Ok(None);
    };
    let pack = AssetPack::open(&path)?;
    Ok(Some(pack))
}

fn run_worker(args: &[String]) -> ExitCode {
    let mut assets_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--assets" if i + 1 < args.len() => {
                assets_path = Some(PathBuf::from(&args[i + 1]));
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
    let assets = match load_assets_optional(assets_path) {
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

    let t0 = std::time::Instant::now();
    let assets = match load_assets_optional(assets_path) {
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
        render_panorama(&std::sync::Arc::new(scene), assets.as_ref(), cam, env)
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
        "mc-render {} — headless Minecraft 1.21+ 3D world renderer\n\
         \n\
         Usage:\n\
           mc-render [worker] [--assets <render-assets.zip>]\n\
               Persistent JSON-lines stdio worker (reads MC_RENDER_ASSETS / CP_RENDER_ASSETS / /assets/render-assets.zip).\n\
           mc-render render --world <map.zip|dir> --out <out.webp|out.png> [--assets <render-assets.zip>]\n\
               [--x 0 --y 72 --z 0 --yaw 0 --pitch 0 --fov 75 --width 1280 --height 720 --night-vision --panorama\n\
               --time-of-day 6000 --weather clear|rain|thunder]",
        env!("CARGO_PKG_VERSION")
    );
}
