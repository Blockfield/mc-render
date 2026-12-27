//! `mc-render-gpu`: pictures of worlds and people with traced light, for promotion.
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mc_render::gpu::{
    Care, Denoiser, Device, Gpu, Grade, Guides, Quality, Reel, Rgb, Traced, View, develop,
    filtered, moments,
};
use mc_render::preview::write_image_output;
use mc_render::shot::{Shot, Stage, barrels};

const USAGE: &str = "\
Usage: mc-render-gpu --shot <shot.json> --out <out.png|webp> [--assets <render-assets.zip>]
                     [--draft | --samples <1..65536>] [--frame <N>]
                     [--bounces <0..16>] [--denoiser <libOpenImageDenoise.so>]
                     [--denoiser-device auto|cuda|cpu] [--denoiser-quality fast|balanced|high]
                     [--guides cleaned|noisy|traced] [--looks <1..64>] [--seed <N>]
       mc-render-gpu --shot <shot.json> --out <folder> --frames <from>..<to> ...
                     a clip; frames already in the folder are left as they are
       mc-render-gpu --queue <shot>,<shot>... --out <folder> --encoder <program>
                     --denoiser <libOpenImageDenoise.so> [--video <width>x<height>]
                     [--world <folder>] ...
                     a video of each shot as soon as its file is there, .json or packed .zst;
                     the encoder is started as `<program> <name> <width> <height> <frames> <file>`
                     and reads frames of NV12; the world is read while the first shot is on its way
       mc-render-gpu --queue ... --raster [--light <folder>]
                     the same many times faster: triangles are drawn without rays, which only
                     bake the light that stands still; needs no denoiser; the folder keeps
                     that light for the next runs, up to 1 GiB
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
    device: Option<Device>,
    care: Option<Care>,
    guides: Option<Guides>,
    looks: Option<u32>,
    bounces: Option<u32>,
    seed: u32,
    queue: Vec<PathBuf>,
    encoder: Option<PathBuf>,
    video: Option<[u32; 2]>,
    world: Option<PathBuf>,
    draft: bool,
    raster: bool,
    light: Option<PathBuf>,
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
            "--denoiser-device" => {
                options.device = Some(match value()?.as_str() {
                    "auto" => Device::Fastest,
                    "cuda" => Device::Cuda,
                    "cpu" => Device::Processor,
                    _ => return Err("--denoiser-device is auto, cuda or cpu".to_owned()),
                });
            }
            "--denoiser-quality" => {
                options.care = Some(match value()?.as_str() {
                    "fast" => Care::Fast,
                    "balanced" => Care::Balanced,
                    "high" => Care::High,
                    _ => return Err("--denoiser-quality is fast, balanced or high".to_owned()),
                });
            }
            "--guides" => {
                options.guides = Some(match value()?.as_str() {
                    "cleaned" => Guides::Cleaned,
                    "noisy" => Guides::Noisy,
                    "traced" => Guides::Traced,
                    _ => return Err("--guides is cleaned, noisy or traced".to_owned()),
                });
            }
            "--looks" => {
                let count = value()?.parse().ok().filter(|n| (1..=64).contains(n));
                options.looks = Some(count.ok_or("--looks must be 1..64")?);
            }
            "--seed" => options.seed = value()?.parse().map_err(|_| "--seed is a number")?,
            "--bounces" => {
                let count = value()?.parse().ok().filter(|n| *n <= 16);
                options.bounces = Some(count.ok_or("--bounces must be 0..16")?);
            }
            "--queue" => options.queue = value()?.split(',').map(PathBuf::from).collect(),
            "--encoder" => options.encoder = Some(value()?.into()),
            "--video" => {
                let sides = value()?.split_once('x');
                let sides = sides.and_then(|(w, h)| Some([w.parse().ok()?, h.parse().ok()?]));
                options.video = Some(sides.ok_or("--video must be <width>x<height>")?);
            }
            "--world" => options.world = Some(value()?.into()),
            "--draft" => options.draft = true,
            "--light" => options.light = Some(value()?.into()),
            "--raster" => options.raster = true,
            "--check" => options.check = true,
            "--barrels" => options.barrels = true,
            other => return Err(format!("unknown flag {other:?}\n{USAGE}")),
        }
    }
    Ok(options)
}

/// Frames that wait for the next stage, so that the card always has work.
const WAITING: usize = 2;
/// Rays that look at colours and normals for every sample, when those are not cleaned.
const LOOKS: u32 = 3;
/// Clips are shorter than this many frames, as a power of two, so seeds never share noise.
const SEED_SHIFT: u32 = 16;
/// Threads that finish and pack pictures.
const WRITERS: usize = 4;
/// How long a queue waits for its next shot.
const PATIENCE: Duration = Duration::from_secs(600);

impl Options {
    fn quality(&self) -> Quality {
        let usual = if self.draft {
            Quality::DRAFT
        } else {
            Quality::FINAL
        };
        let looks = match (self.guides, &self.denoiser) {
            (Some(Guides::Traced), Some(_)) => self.looks.unwrap_or(LOOKS),
            _ => 0,
        };
        Quality {
            looks,
            samples: self.samples.unwrap_or(usual.samples),
            bounces: self.bounces.unwrap_or(usual.bounces),
        }
    }

    fn open_denoiser(&self) -> Result<Option<Denoiser>, String> {
        let Some(library) = &self.denoiser else {
            return Ok(None);
        };
        let guides = self.guides.unwrap_or(Guides::Cleaned);
        let device = self.device.unwrap_or(Device::Fastest);
        let usual = if self.draft { Care::Fast } else { Care::High };
        let care = self.care.unwrap_or(usual);
        let denoiser = Denoiser::open(library, device, guides, care)?;
        eprintln!("noise is cleaned on {}", denoiser.runs_on());
        Ok(Some(denoiser))
    }
}

/// Turns the pixels of a frame into light without noise.
enum Cleaner {
    Neural(Denoiser),
    Simple,
}

impl Cleaner {
    fn clean(&mut self, gpu: &Gpu, traced: Traced, width: usize) -> Result<Vec<Rgb>, String> {
        match self {
            Self::Neural(denoiser) => gpu.read(traced, |pixels| denoiser.clean(pixels, width))?,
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
    let shot = Shot::read(shot)?;
    let frames = wanted(out, options)?;
    let mut cleaner = options
        .open_denoiser()?
        .map_or(Cleaner::Simple, Cleaner::Neural);
    let slim = matches!(cleaner, Cleaner::Neural(_));
    let stage = Stage::load(&shot, options.assets.as_deref())?;
    let gpu = Gpu::open()?;
    let images = &stage.images.list;
    let still = gpu.keep(&stage.terrain, &stage.clouds, &stage.lying, images);
    eprintln!(
        "{} ready in {:.2} s",
        gpu.name,
        start.elapsed().as_secs_f64()
    );
    let quality = options.quality();
    let start = Instant::now();
    let count = frames.len();
    let (width, height) = (shot.camera.width, shot.camera.height);
    let (send_posed, posed) = sync_channel(WAITING);
    let (send_traced, noisy) = sync_channel::<(PathBuf, Grade, Traced)>(WAITING);
    let (send_clean, cleaned) = sync_channel::<(PathBuf, Grade, Vec<Rgb>)>(WAITING);
    let (gpu, shot, stage) = (&gpu, &shot, &stage);
    let cleaned = Arc::new(Mutex::new(cleaned));
    std::thread::scope(|scope| {
        scope.spawn(move || {
            for (frame, file) in frames {
                let mut view = View::of(shot, stage.origin, frame);
                view.frame = view.frame.wrapping_add(options.seed << SEED_SHIFT);
                let moments = moments(shot, stage, frame);
                if send_posed
                    .send((file, Grade::of(shot, frame), moments, view))
                    .is_err()
                {
                    break;
                }
            }
        });
        let mut workers = vec![scope.spawn(move || {
            for (file, grade, traced) in noisy {
                let light = cleaner.clean(gpu, traced, width as usize)?;
                if send_clean.send((file, grade, light)).is_err() {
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
                    let Ok((file, grade, light)) = next else {
                        return Ok(());
                    };
                    let picture = develop(light, width as usize, &grade);
                    write(&file, (width, height), &picture)?;
                }
            }));
        }
        drop(cleaned);
        for (file, grade, moments, view) in posed {
            let raised = gpu.raise(&still, &moments, view, quality)?;
            let traced = gpu.trace(raised, slim)?;
            if send_traced.send((file, grade, traced)).is_err() {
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

/// Draws a video of every shot in the queue.
fn queue(out: &Path, options: &Options) -> Result<(), String> {
    let start = Instant::now();
    let reel = Reel {
        shots: options.queue.clone(),
        patience: PATIENCE,
        out: out.to_owned(),
        encoder: options.encoder.clone().ok_or("--queue needs --encoder")?,
        size: options.video,
        assets: options.assets.clone(),
        world: options.world.clone(),
        light: options.light.clone(),
        quality: options.quality(),
    };
    let denoiser = if options.raster {
        None
    } else {
        Some(
            options
                .open_denoiser()?
                .ok_or("--queue needs --denoiser or --raster")?,
        )
    };
    let gpu = Gpu::open()?;
    eprintln!(
        "{} open in {:.2} s",
        gpu.name,
        start.elapsed().as_secs_f64()
    );
    reel.draw(&gpu, denoiser)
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
        let found = barrels(&Shot::read(shot)?, options.assets.as_deref())?;
        println!("{}", serde_json::json!(found));
        return Ok(());
    }
    if let (false, Some(out)) = (options.queue.is_empty(), &options.out) {
        return queue(out, &options);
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
