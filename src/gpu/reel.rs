//! Clips one after another on a card that never waits: while one frame is traced, the frames before it
//! are cleaned, finished and encoded, the frames after it are posed, and the next clip is loaded.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::{Denoiser, Finisher, Gpu, Moment, Quality, Raised, Still, Traced, View};
use crate::packed;
use crate::shot::{Shot, Stage};

/// Threads that pose frames and put them on the card.
const POSERS: usize = 3;
/// Frames that wait between two stages.
const WAITING: usize = 2;
/// How often a clip that has not come yet is looked for.
const LOOK: Duration = Duration::from_millis(50);
/// A file that cannot be read this long after its last change is broken, not on its way.
const SETTLED: Duration = Duration::from_secs(3);

/// Clips to draw and where they go.
pub struct Reel {
    /// Shots, packed or as JSON; each is drawn as soon as it is there, the first ones first.
    pub shots: Vec<PathBuf>,
    /// How long to wait for the next of them.
    pub patience: Duration,
    /// Folder for `<shot>.mp4`.
    pub out: PathBuf,
    /// Program that makes a video of NV12 frames from its input:
    /// `<encoder> <shot> <width> <height> <frames> <file>`.
    pub encoder: PathBuf,
    /// Size of the video; without it that of the shot.
    pub size: Option<[u32; 2]>,
    pub assets: Option<PathBuf>,
    pub quality: Quality,
}

/// A clip whose still parts are on the card.
struct Scene {
    name: String,
    shot: Shot,
    stage: Stage,
    still: Still,
    since: Instant,
}

/// One frame of a clip.
#[derive(Clone)]
struct Job {
    scene: Arc<Scene>,
    frame: usize,
}

impl Job {
    fn is_last(&self) -> bool {
        self.frame + 1 == self.scene.shot.frames()
    }
}

/// Time that the stages have worked, summed over their threads.
#[derive(Default)]
struct Spent([AtomicU64; 7]);

impl Spent {
    const NAMES: [&str; 7] = [
        "load", "pose", "raise", "trace", "denoise", "finish", "encode",
    ];

    fn on<T>(&self, stage: usize, work: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let done = work();
        self.0[stage].fetch_add(start.elapsed().as_micros() as u64, Relaxed);
        done
    }

    fn say(&self, frames: usize) {
        for (name, spent) in Self::NAMES.iter().zip(&self.0) {
            let each = spent.load(Relaxed) as f64 / 1000.0 / frames.max(1) as f64;
            println!("{name:8} {each:7.1} ms a frame");
        }
    }
}

impl Reel {
    /// Draws all clips. Says `got <shot>` when a clip is read, `broken <shot>` when it has to be
    /// sent again, and `clip <shot> <frames>` when its video is whole.
    pub fn draw(&self, gpu: &Gpu, denoiser: Denoiser) -> Result<(), String> {
        std::fs::create_dir_all(&self.out)
            .map_err(|e| format!("create {}: {e}", self.out.display()))?;
        let spent = Spent::default();
        let stop = AtomicBool::new(false);
        let failed = Mutex::new(None);
        let watch = |done: Result<(), String>| {
            if let Err(wrong) = done {
                stop.store(true, Relaxed);
                if let Ok(mut first) = failed.lock() {
                    first.get_or_insert(wrong);
                }
            }
        };
        let (spent, stop, watch) = (&spent, &stop, &watch);
        let start = Instant::now();
        let (send_scene, scenes) = sync_channel(0);
        let (send_jobs, jobs): (Vec<_>, Vec<_>) = (0..POSERS).map(|_| sync_channel(1)).unzip();
        let (send_raised, raised): (Vec<_>, Vec<_>) = (0..POSERS).map(|_| sync_channel(1)).unzip();
        let (send_traced, traced) = sync_channel(WAITING);
        let (send_clean, clean) = sync_channel(1);
        let (send_planes, planes) = sync_channel(WAITING);
        let frames = std::thread::scope(|scope| {
            scope.spawn(move || watch(self.load(gpu, spent, stop, &send_scene)));
            scope.spawn(move || deal(&scenes, &send_jobs));
            for (jobs, send) in jobs.into_iter().zip(send_raised) {
                scope.spawn(move || watch(pose(gpu, spent, self.quality, &jobs, &send)));
            }
            scope.spawn(move || {
                watch(trace(gpu, spent, &raised, &send_traced));
            });
            scope.spawn(move || watch(cleaned(gpu, spent, denoiser, &traced, &send_clean)));
            scope.spawn(move || watch(self.finish(gpu, spent, &clean, &send_planes)));
            let mut frames = 0;
            let mut encoder: Option<Encoder> = None;
            for (job, planes) in planes {
                let written = (|| {
                    let open = match &mut encoder {
                        Some(open) => open,
                        None => encoder.insert(self.encode(&job.scene)?),
                    };
                    spent.on(6, || open.write(gpu, planes))
                })();
                if written.is_err() {
                    watch(written);
                    break;
                }
                frames += 1;
                if job.is_last()
                    && let Some(open) = encoder.take()
                {
                    scope.spawn(move || watch(open.finish(&job)));
                }
            }
            frames
        });
        if let Ok(Some(wrong)) = failed.into_inner() {
            return Err(wrong);
        }
        println!("{frames} frames in {:.1} s", start.elapsed().as_secs_f64());
        spent.say(frames);
        Ok(())
    }

    /// Loads clips in the order they come, always one ahead.
    fn load(
        &self,
        gpu: &Gpu,
        spent: &Spent,
        stop: &AtomicBool,
        send: &SyncSender<Arc<Scene>>,
    ) -> Result<(), String> {
        let mut left = self.shots.clone();
        let mut waited = Instant::now();
        while !left.is_empty() && !stop.load(Relaxed) {
            let found = left
                .iter()
                .enumerate()
                .find_map(|(place, path)| Some((place, read(path)?)));
            let Some((place, shot)) = found else {
                if waited.elapsed() > self.patience {
                    let names: Vec<String> = left.iter().map(|path| name_of(path)).collect();
                    return Err(format!("never came: {}", names.join(" ")));
                }
                std::thread::sleep(LOOK);
                continue;
            };
            let name = name_of(&left.remove(place));
            println!("got {name}");
            let scene = spent.on(0, || {
                let mut stage = Stage::load(&shot, self.assets.as_deref())?;
                let images = &stage.images.list;
                let still = gpu.keep(&stage.terrain, &stage.clouds, &stage.lying, images);
                (stage.terrain, stage.clouds) = Default::default();
                Ok::<Scene, String>(Scene {
                    name,
                    shot,
                    stage,
                    still,
                    since: Instant::now(),
                })
            })?;
            if send.send(Arc::new(scene)).is_err() {
                break;
            }
            waited = Instant::now();
        }
        Ok(())
    }

    fn size_of(&self, shot: &Shot) -> [u32; 2] {
        self.size.unwrap_or([shot.camera.width, shot.camera.height])
    }

    fn finish(
        &self,
        gpu: &Gpu,
        spent: &Spent,
        clean: &Receiver<(Job, Vec<[u16; 3]>)>,
        send: &SyncSender<(Job, Traced)>,
    ) -> Result<(), String> {
        let mut made: Option<([[u32; 2]; 2], Finisher)> = None;
        for (job, light) in clean {
            let shot = &job.scene.shot;
            let sizes = [[shot.camera.width, shot.camera.height], self.size_of(shot)];
            let finisher = match &mut made {
                Some((of, finisher)) if *of == sizes => finisher,
                _ => {
                    &mut made
                        .insert((sizes, Finisher::new(gpu, sizes[0], sizes[1])?))
                        .1
                }
            };
            let planes = spent.on(5, || finisher.finish(gpu, &light, shot.light.exposure));
            if send.send((job, planes)).is_err() {
                break;
            }
        }
        Ok(())
    }

    fn encode(&self, scene: &Scene) -> Result<Encoder, String> {
        let [width, height] = self.size_of(&scene.shot);
        let file = self.out.join(format!("{}.mp4", scene.name));
        let part = file.with_extension("part.mp4");
        let program = Command::new(&self.encoder)
            .arg(&scene.name)
            .args([width, height].map(|side| side.to_string()))
            .arg(scene.shot.frames().to_string())
            .arg(&part)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| format!("start {}: {e}", self.encoder.display()))?;
        Ok(Encoder {
            program,
            part,
            file,
        })
    }
}

/// A shot from a file that is there and whole; one that stays unreadable is removed.
fn read(path: &Path) -> Option<Shot> {
    let changed = path.metadata().ok()?.modified().ok()?;
    let shot = if path.extension().is_some_and(|kind| kind == "json") {
        std::fs::read(path)
            .map_err(|e| e.to_string())
            .and_then(|bytes| Shot::parse(&bytes))
    } else {
        packed::read(path)
    };
    match shot {
        Ok(shot) => Some(shot),
        Err(wrong) => {
            if changed.elapsed().is_ok_and(|since| since > SETTLED) {
                println!("broken {}: {wrong}", name_of(path));
                // A file that cannot be removed is looked at again.
                let _ = std::fs::remove_file(path);
            }
            None
        }
    }
}

/// `take03` of `job17.take03.zst`.
fn name_of(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    stem.rsplit('.').next().unwrap_or_default().to_owned()
}

/// Hands frames to the posers in turn, so that they come back in order.
fn deal(scenes: &Receiver<Arc<Scene>>, posers: &[SyncSender<Job>]) {
    let mut turn = (0..posers.len()).cycle();
    for scene in scenes {
        for frame in 0..scene.shot.frames() {
            let job = Job {
                scene: Arc::clone(&scene),
                frame,
            };
            if turn
                .next()
                .is_none_or(|poser| posers[poser].send(job).is_err())
            {
                return;
            }
        }
    }
}

fn pose(
    gpu: &Gpu,
    spent: &Spent,
    quality: Quality,
    jobs: &Receiver<Job>,
    send: &SyncSender<(Job, Raised)>,
) -> Result<(), String> {
    for job in jobs {
        let Scene {
            shot, stage, still, ..
        } = &*job.scene;
        let moments = spent.on(1, || moments(shot, stage, job.frame));
        let view = View {
            origin: stage.origin,
            light: shot.light,
            frame: job.frame as u32,
        };
        let raised = spent.on(2, || gpu.raise(still, &moments, view, quality))?;
        if send.send((job, raised)).is_err() {
            break;
        }
    }
    Ok(())
}

/// Everything that moves in a frame, moment by moment.
pub fn moments(shot: &Shot, stage: &Stage, frame: usize) -> Vec<Moment> {
    let count = shot.shutter.moments;
    (frame * count..(frame + 1) * count)
        .into_par_iter()
        .map(|moment| Moment {
            camera: shot.camera_at(moment),
            moving: stage.moving(shot, moment),
            lying: stage.lying.by(moment),
        })
        .collect()
}

fn trace(
    gpu: &Gpu,
    spent: &Spent,
    posers: &[Receiver<(Job, Raised)>],
    send: &SyncSender<(Job, Traced)>,
) -> Result<(), String> {
    for poser in posers.iter().cycle() {
        let Ok((job, raised)) = poser.recv() else {
            break;
        };
        let traced = spent.on(3, || gpu.trace(raised, true))?;
        if send.send((job, traced)).is_err() {
            break;
        }
    }
    Ok(())
}

fn cleaned(
    gpu: &Gpu,
    spent: &Spent,
    mut denoiser: Denoiser,
    traced: &Receiver<(Job, Traced)>,
    send: &SyncSender<(Job, Vec<[u16; 3]>)>,
) -> Result<(), String> {
    for (job, traced) in traced {
        let width = job.scene.shot.camera.width as usize;
        let light = gpu.read(traced, |pixels| {
            spent.on(4, || denoiser.clean(pixels, width))
        })??;
        if send.send((job, light)).is_err() {
            break;
        }
    }
    Ok(())
}

/// A program that turns frames into a video.
struct Encoder {
    program: Child,
    part: PathBuf,
    file: PathBuf,
}

impl Encoder {
    fn write(&mut self, gpu: &Gpu, planes: Traced) -> Result<(), String> {
        let input = self.program.stdin.as_mut().ok_or("the encoder is closed")?;
        gpu.read(planes, |bytes| input.write_all(bytes))?
            .map_err(|e| format!("the encoder stopped: {e}"))
    }

    /// Waits for the program to end; the video gets its name only when it is whole.
    fn finish(mut self, last: &Job) -> Result<(), String> {
        drop(self.program.stdin.take());
        let ended = self.program.wait().map_err(|e| e.to_string())?;
        let Job { scene, frame } = last;
        if !ended.success() {
            return Err(format!("the encoder of {} failed: {ended}", scene.name));
        }
        std::fs::rename(&self.part, &self.file)
            .map_err(|e| format!("write {}: {e}", self.file.display()))?;
        let spent = scene.since.elapsed().as_secs_f64();
        println!("clip {} {} {spent:.1} s", scene.name, frame + 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_is_named_after_its_shot_without_the_job() {
        let names = ["ready/job17.take03.zst", "take03.json"].map(|p| name_of(Path::new(p)));
        assert_eq!(names, ["take03", "take03"]);
    }

    #[test]
    fn a_file_still_on_its_way_is_left_alone() {
        let folder = std::env::temp_dir().join(format!("mc-render-reel-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("job.take00.json");
        std::fs::write(&path, br#"{"world": "w", "camera""#).unwrap();
        assert!(read(&path).is_none() && path.exists());
        let old = std::time::SystemTime::now() - 2 * SETTLED;
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(old).unwrap();
        assert!(read(&path).is_none() && !path.exists());
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
