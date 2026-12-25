//! `mc-render-gpu`: pictures of worlds and people with traced light, for promotion.
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mc_render::gpu::{Denoiser, Gpu, Moment, Quality, Rgb, Traced, View, develop, filtered};
use mc_render::preview::write_image_output;
use mc_render::shot::{Shot, Stage, barrels};

const USAGE: &str = "\
Usage: mc-render-gpu --shot <shot.json> --out <out.png|webp> [--assets <render-assets.zip>]
                     [--draft | --samples <1..65536>] [--frame <N>]
                     [--denoiser <libOpenImageDenoise.so>]
       mc-render-gpu --shot <shot.json> --out <folder> --frames <from>..<to> ...
                     a clip; frames already in the folder are left as they are
       mc-render-gpu --shot <shot.json> --barrels
                     where the gun of every actor ends and points, as JSON
       mc-render-gpu --check    is there a video card that can trace rays
       mc-render-gpu --version";

#[derive(Default)]
struct Options {
    shot: Option<PathBuf>,
    out: Option<PathBuf>,
    assets: Option<PathBuf>,
    samples: Option<u32>,
    frame: usize,
    frames: Option<Range<usize>>,
    denoiser: Option<PathBuf>,
    draft: bool,
    check: bool,
    barrels: bool,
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
            "--frames" => {
                let ends = value()?.split_once("..");
                let ends = ends.and_then(|(a, b)| Some(a.parse().ok()?..b.parse().ok()?));
                options.frames = Some(ends.ok_or("--frames must be <from>..<to>")?);
            }
            "--denoiser" => options.denoiser = Some(value()?.into()),
            "--draft" => options.draft = true,
            "--check" => options.check = true,
            "--barrels" => options.barrels = true,
            other => return Err(format!("unknown flag {other:?}\n{USAGE}")),
        }
    }
    Ok(options)
}

/// Frames that wait for the next stage, so that the card always has work.
const WAITING: usize = 2;
/// Threads that finish and pack pictures.
const WRITERS: usize = 4;

/// Turns the pixels of a frame into light without noise.
enum Cleaner {
    Neural(Denoiser),
    Simple,
}

impl Cleaner {
    fn clean(&mut self, gpu: &Gpu, traced: Traced, width: usize) -> Result<Vec<Rgb>, String> {
        match self {
            Self::Neural(denoiser) => denoiser.clean(&gpu.receive(traced)?, width),
            Self::Simple => Ok(filtered(&gpu.receive(traced)?, width)),
        }
    }
}

/// The frames to draw with their files; a clip leaves out those that are already there.
fn wanted(out: &Path, options: &Options) -> Result<Vec<(usize, PathBuf)>, String> {
    let Some(frames) = options.frames.clone() else {
        return Ok(vec![(options.frame, out.to_owned())]);
    };
    std::fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    Ok(frames
        .map(|frame| (frame, out.join(format!("{frame:05}.png"))))
        .filter(|(_, file)| !file.exists())
        .collect())
}

/// A picture gets its name only when it is whole, so that a clip can be continued.
fn write(file: &Path, (width, height): (u32, u32), picture: &[u8]) -> Result<(), String> {
    let kind = file.extension().unwrap_or_default().to_string_lossy();
    let part = file.with_extension(format!("part.{kind}"));
    write_image_output(&part, width, height, picture, false)?;
    std::fs::rename(&part, file).map_err(|e| format!("write {}: {e}", file.display()))
}

fn draw(shot: &Path, out: &Path, options: &Options) -> Result<(), String> {
    let start = Instant::now();
    let bytes = std::fs::read(shot).map_err(|e| format!("read {}: {e}", shot.display()))?;
    let shot = Shot::parse(&bytes)?;
    let frames = wanted(out, options)?;
    let mut cleaner = match &options.denoiser {
        Some(library) => Cleaner::Neural(Denoiser::open(library, options.draft)?),
        None => Cleaner::Simple,
    };
    let slim = matches!(cleaner, Cleaner::Neural(_));
    let mut stage = Stage::load(&shot, options.assets.as_deref())?;
    let gpu = Gpu::open()?;
    let mut still = gpu.keep(&stage.terrain, &stage.clouds);
    eprintln!(
        "{} ready in {:.2} s",
        gpu.name,
        start.elapsed().as_secs_f64()
    );
    let mut quality = if options.draft {
        Quality::DRAFT
    } else {
        Quality::FINAL
    };
    quality.samples = options.samples.unwrap_or(quality.samples);
    let start = Instant::now();
    let count = frames.len();
    let (width, height) = (shot.camera.width, shot.camera.height);
    let (send_posed, posed) = sync_channel(WAITING);
    let (send_traced, noisy) = sync_channel::<(PathBuf, Traced)>(WAITING);
    let (send_clean, cleaned) = sync_channel::<(PathBuf, Vec<Rgb>)>(WAITING);
    let (gpu, shot) = (&gpu, &shot);
    let cleaned = Arc::new(Mutex::new(cleaned));
    std::thread::scope(|scope| {
        scope.spawn(move || {
            for (frame, file) in frames {
                let first = frame * shot.shutter.moments;
                let moments: Vec<Moment> = (first..first + shot.shutter.moments)
                    .map(|moment| Moment {
                        camera: shot.camera_at(moment),
                        moving: stage.moving(shot, moment),
                    })
                    .collect();
                let view = View {
                    origin: stage.origin,
                    light: shot.light,
                    frame: frame as u32,
                };
                let images = stage.images.list.clone();
                if send_posed.send((file, moments, view, images)).is_err() {
                    break;
                }
            }
        });
        let mut workers = vec![scope.spawn(move || {
            for (file, traced) in noisy {
                let light = cleaner.clean(gpu, traced, width as usize)?;
                if send_clean.send((file, light)).is_err() {
                    break;
                }
            }
            Ok::<(), String>(())
        })];
        for _ in 0..WRITERS {
            let cleaned = Arc::clone(&cleaned);
            workers.push(scope.spawn(move || {
                loop {
                    let next = cleaned.lock().map_err(|e| e.to_string())?.recv();
                    let Ok((file, light)) = next else {
                        return Ok(());
                    };
                    let picture = develop(light, width as usize, shot.light.exposure);
                    write(&file, (width, height), &picture)?;
                }
            }));
        }
        drop(cleaned);
        for (file, moments, view, images) in posed {
            let traced = gpu.trace(&mut still, &moments, &images, view, quality, slim)?;
            if send_traced.send((file, traced)).is_err() {
                break;
            }
        }
        drop(send_traced);
        for worker in workers {
            worker.join().map_err(|_| "a worker failed".to_owned())??;
        }
        Ok::<(), String>(())
    })?;
    let spent = start.elapsed().as_secs_f64();
    eprintln!("{count} frames in {spent:.2} s");
    Ok(())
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
    if let (Some(shot), true) = (&options.shot, options.barrels) {
        let bytes = std::fs::read(shot).map_err(|e| format!("read {}: {e}", shot.display()))?;
        let found = barrels(&Shot::parse(&bytes)?, options.assets.as_deref())?;
        println!("{}", serde_json::json!(found));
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
