//! `mc-render-gpu`: pictures of worlds and people with traced light, for promotion.
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use mc_render::gpu::{Gpu, Quality, develop};
use mc_render::preview::write_image_output;
use mc_render::shot::{Shot, Stage};

const USAGE: &str = "\
Usage: mc-render-gpu --shot <shot.json> --out <out.png|webp> [--assets <render-assets.zip>]
                     [--draft | --samples <1..65536>] [--frame <N>]
       mc-render-gpu --check    is there a video card that can trace rays
       mc-render-gpu --version";

#[derive(Default)]
struct Options {
    shot: Option<PathBuf>,
    out: Option<PathBuf>,
    assets: Option<PathBuf>,
    samples: Option<u32>,
    frame: usize,
    draft: bool,
    check: bool,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options::default();
    let mut rest = args.iter();
    while let Some(flag) = rest.next() {
        let mut value = || rest.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--shot" => options.shot = Some(value()?.into()),
            "--out" => options.out = Some(value()?.into()),
            "--assets" => options.assets = Some(value()?.into()),
            "--samples" => {
                let count = value()?.parse().ok().filter(|n| (1..=65536).contains(n));
                options.samples = Some(count.ok_or("--samples must be 1..65536")?);
            }
            "--frame" => options.frame = value()?.parse().map_err(|_| "--frame is a number")?,
            "--draft" => options.draft = true,
            "--check" => options.check = true,
            other => return Err(format!("unknown flag {other:?}\n{USAGE}")),
        }
    }
    Ok(options)
}

fn draw(shot: &Path, out: &Path, options: &Options) -> Result<(), String> {
    let mut mark = Instant::now();
    let mut passed = |what: &str| {
        eprintln!("{what}: {:.2} s", mark.elapsed().as_secs_f64());
        mark = Instant::now();
    };
    let bytes = std::fs::read(shot).map_err(|e| format!("read {}: {e}", shot.display()))?;
    let shot = Shot::parse(&bytes)?;
    let mut stage = Stage::load(&shot, options.assets.as_deref())?;
    let people = stage.people(&shot, options.frame);
    let triangles =
        |mesh: &mc_render::mesh::Mesh| mesh.solid.corners.len() + mesh.pierced.corners.len();
    passed(&format!(
        "scene, {} triangles of terrain, {} of people, {} lamps",
        triangles(&stage.terrain),
        triangles(&people),
        stage.terrain.lamps.len()
    ));
    let gpu = Gpu::open()?;
    let still = gpu.keep(&stage.terrain, &stage.clouds);
    passed(&format!("{} ready", gpu.name));
    let mut quality = if options.draft {
        Quality::DRAFT
    } else {
        Quality::FINAL
    };
    quality.samples = options.samples.unwrap_or(quality.samples);
    let view = (shot.camera, stage.origin);
    let pixels = gpu.trace(
        &still,
        &people,
        &stage.images.list,
        view,
        shot.light,
        quality,
    )?;
    passed(&format!("{} samples", quality.samples));
    let (width, height) = (shot.camera.width, shot.camera.height);
    let picture = develop(&pixels, width as usize, shot.light.exposure);
    passed("developed");
    write_image_output(out, width, height, &picture, false).map(|_| ())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["--version"] {
        println!("mc-render-gpu {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let options = parse(&args)?;
    if options.check {
        println!("{} traces rays", Gpu::open()?.name);
        return Ok(());
    }
    match (&options.shot, &options.out) {
        (Some(shot), Some(out)) => draw(shot, out, &options),
        _ => Err(USAGE.to_owned()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(wrong) => {
            eprintln!("mc-render-gpu: {wrong}");
            ExitCode::FAILURE
        }
    }
}
