//! Clips one after another on a card that never waits: while one frame is traced, the frames before it
//! are cleaned, finished and encoded, the frames after it are posed, and the next clip is loaded.
use std::io::Write;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::baked::Baked;
use super::denoise::Place;
use super::raster::{Painter, Scenery};
use super::{Denoiser, Finisher, Gpu, Light, Moment, Quality, Raised, Still, Traced, View};
use crate::ground::Ground;
use crate::shot::{Shot, Stage};

/// Threads that pose frames and put them on the card.
const POSERS: usize = 3;
/// Frames that wait between two stages.
const WAITING: usize = 2;
/// Frames that stay on the card from the first ray to the finished picture, all at once.
const PLACES: usize = 7;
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
    /// World to read while the first shot is on its way.
    pub world: Option<PathBuf>,
    /// Folder that keeps baked light for the next runs.
    pub light: Option<PathBuf>,
    pub quality: Quality,
}

/// A clip whose still parts are on the card.
struct Scene {
    name: String,
    shot: Shot,
    stage: Stage,
    still: Still,
    /// Baked light and shadows, when frames are drawn without rays.
    scenery: Option<Scenery>,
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

/// A place on the card for one frame; it goes back to the others when the frame is done with it.
struct Slot {
    place: Option<Place>,
    home: Sender<Place>,
}

impl Slot {
    fn place(&self) -> &Place {
        self.place
            .as_ref()
            .expect("a slot keeps its place until it is dropped")
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if let Some(place) = self.place.take() {
            // Nobody waits for places once the last frame is traced.
            let _ = self.home.send(place);
        }
    }
}

/// Places for frames of one size.
struct Slots {
    area: (usize, usize),
    free: Receiver<Place>,
    home: Sender<Place>,
}

impl Slots {
    fn open(gpu: &Gpu, denoiser: &mut Denoiser, area: (usize, usize)) -> Result<Self, String> {
        let (home, free) = channel();
        for _ in 0..PLACES {
            home.send(denoiser.place(gpu, area)?)
                .map_err(|e| e.to_string())?;
        }
        Ok(Self { area, free, home })
    }

    fn take(&self) -> Result<Slot, String> {
        Ok(Slot {
            place: Some(self.free.recv().map_err(|e| e.to_string())?),
            home: self.home.clone(),
        })
    }
}

/// The light of a frame on its way to the filter.
enum Noisy {
    Sent(Traced),
    Placed(Slot, Option<wgpu::SubmissionIndex>),
}

/// The light of a frame after the filter.
enum Clean {
    Halves(Vec<[u16; 3]>),
    Placed(Slot),
    /// Drawn without rays, so there was nothing to clean.
    Painted(wgpu::Buffer),
}

/// The finished picture on its way, with the place that the card may still read it from.
struct Picture {
    planes: Traced,
    slot: Option<Slot>,
}

/// What threads of a reel spend time on: `card` is the wait for the light of a frame, and `planes`
/// that for its finished picture.
#[derive(Debug, Clone, Copy)]
enum Work {
    Read,
    Load,
    Pose,
    Raise,
    Trace,
    Card,
    Denoise,
    Finish,
    Planes,
    Encode,
}

/// Time that the stages have worked, summed over their threads.
#[derive(Default)]
struct Spent([AtomicU64; Spent::NAMES.len()]);

impl Spent {
    const NAMES: [&str; 10] = [
        "read", "load", "pose", "raise", "trace", "card", "denoise", "finish", "planes", "encode",
    ];

    fn since(&self, work: Work, start: Instant) {
        self.0[work as usize].fetch_add(start.elapsed().as_micros() as u64, Relaxed);
    }

    fn on<T>(&self, work: Work, doing: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let done = doing();
        self.since(work, start);
        done
    }

    /// [`Gpu::read`] with the wait and the look apart.
    fn read<T>(
        &self,
        gpu: &Gpu,
        traced: Traced,
        [wait, doing]: [Work; 2],
        look: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, String> {
        let asked = Instant::now();
        gpu.read(traced, |bytes| {
            self.since(wait, asked);
            self.on(doing, || look(bytes))
        })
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
    /// sent again, and `clip <shot> <frames> <seconds> s <size> bytes` when its video is whole.
    /// Without a denoiser frames are drawn without rays.
    pub fn draw(&self, gpu: &Gpu, denoiser: Option<Denoiser>) -> Result<(), String> {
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
        let painter = denoiser.is_none().then(|| Painter::new(gpu));
        let denoiser = denoiser.map(Mutex::new);
        let (spent, stop, watch) = (&spent, &stop, &watch);
        let (painter, denoiser) = (painter.as_ref(), denoiser.as_ref());
        let start = Instant::now();
        let (send_scene, scenes) = sync_channel(0);
        let (send_jobs, jobs): (Vec<_>, Vec<_>) = (0..POSERS).map(|_| sync_channel(1)).unzip();
        let (send_clean, clean) = sync_channel(1);
        let (send_pictures, pictures) = sync_channel(WAITING);
        let frames = std::thread::scope(|scope| {
            scope.spawn(move || watch(self.load(gpu, painter, spent, stop, &send_scene)));
            scope.spawn(move || deal(&scenes, &send_jobs));
            if let Some(denoiser) = denoiser {
                let (send_raised, raised): (Vec<_>, Vec<_>) =
                    (0..POSERS).map(|_| sync_channel(1)).unzip();
                let (send_traced, traced) = sync_channel(WAITING);
                for (jobs, send) in jobs.into_iter().zip(send_raised) {
                    scope.spawn(move || watch(pose(gpu, spent, self.quality, &jobs, &send)));
                }
                scope.spawn(move || {
                    watch(trace(gpu, spent, denoiser, &raised, &send_traced));
                });
                scope.spawn(move || watch(cleaned(gpu, spent, denoiser, &traced, &send_clean)));
            } else if let Some(painter) = painter {
                let (send_painted, painted): (Vec<_>, Vec<_>) =
                    (0..POSERS).map(|_| sync_channel(1)).unzip();
                for (jobs, send) in jobs.into_iter().zip(send_painted) {
                    scope.spawn(move || watch(paint(gpu, painter, spent, &jobs, &send)));
                }
                scope.spawn(move || gathered(&painted, &send_clean));
            }
            scope.spawn(move || watch(self.finish(gpu, spent, &clean, &send_pictures)));
            let mut frames = 0;
            let mut encoder: Option<Encoder> = None;
            for (job, picture) in pictures {
                let written = (|| {
                    let open = match &mut encoder {
                        Some(open) => open,
                        None => encoder.insert(self.encode(&job.scene)?),
                    };
                    open.write(gpu, spent, picture)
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
        painter: Option<&Painter>,
        spent: &Spent,
        stop: &AtomicBool,
        send: &SyncSender<Arc<Scene>>,
    ) -> Result<(), String> {
        let assets = self.assets.as_deref();
        let mut ground = Ground::new(assets)?;
        if let Some(world) = &self.world {
            ground.visit(world)?;
        }
        let mut baked = Baked::new(self.light.clone())?;
        let mut left = self.shots.clone();
        let mut waited = Instant::now();
        while !left.is_empty() && !stop.load(Relaxed) {
            let found = left
                .iter()
                .enumerate()
                .find_map(|(place, path)| Some((place, read(path, spent)?)));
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
            let scene = spent.on(Work::Load, || {
                let mut stage = Stage::on(&mut ground, &shot, assets)?;
                let images = &stage.images.list;
                let still = gpu.keep(&stage.terrain, &stage.clouds, &stage.lying, images);
                let scenery = painter
                    .map(|painter| {
                        let first = moments(&shot, &stage, 0);
                        let first = first.first().ok_or("a shot without moments")?;
                        let view = View {
                            origin: stage.origin,
                            light: shot.light,
                            frame: 0,
                        };
                        let terrain = &stage.terrain;
                        let setting = baked.setting(&shot, assets)?;
                        let light = (&mut baked, &setting);
                        gpu.scenery(painter, &still, terrain, &view, first, light)
                    })
                    .transpose()?;
                (stage.terrain, stage.clouds) = Default::default();
                Ok::<Scene, String>(Scene {
                    name,
                    shot,
                    stage,
                    still,
                    scenery,
                    since: Instant::now(),
                })
            })?;
            if send.send(Arc::new(scene)).is_err() {
                break;
            }
            waited = Instant::now();
        }
        baked.tidy()
    }

    fn size_of(&self, shot: &Shot) -> [u32; 2] {
        self.size.unwrap_or([shot.camera.width, shot.camera.height])
    }

    fn finish(
        &self,
        gpu: &Gpu,
        spent: &Spent,
        clean: &Receiver<(Job, Clean)>,
        send: &SyncSender<(Job, Picture)>,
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
            let stops = shot.light.exposure;
            let picture = spent.on(Work::Finish, || match light {
                Clean::Halves(light) => Picture {
                    planes: finisher.finish(gpu, Light::Halves(&light), stops),
                    slot: None,
                },
                Clean::Placed(slot) => Picture {
                    planes: finisher.finish(gpu, Light::Placed(&slot.place().clean), stops),
                    slot: Some(slot),
                },
                Clean::Painted(light) => Picture {
                    planes: finisher.finish(gpu, Light::Placed(&light), stops),
                    slot: None,
                },
            });
            if send.send((job, picture)).is_err() {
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
        if let Some(input) = &program.stdin {
            widen(input.as_fd());
        }
        Ok(Encoder {
            program,
            part,
            file,
        })
    }
}

/// Bytes that a pipe to an encoder holds: as many as anybody may ask for.
const PIPE: libc::c_int = 1 << 20;

/// Makes a pipe take a frame in a few pieces; one that stays narrow only works slower.
fn widen(pipe: BorrowedFd) {
    // SAFETY: the descriptor is open for as long as it is borrowed, and the call touches no memory.
    unsafe { libc::fcntl(pipe.as_raw_fd(), libc::F_SETPIPE_SZ, PIPE) };
}

/// A shot from a file that is there and whole; one that stays unreadable is removed.
fn read(path: &Path, spent: &Spent) -> Option<Shot> {
    let changed = path.metadata().ok()?.modified().ok()?;
    let start = Instant::now();
    match Shot::read(path) {
        Ok(shot) => {
            spent.since(Work::Read, start);
            Some(shot)
        }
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
        let moments = spent.on(Work::Pose, || moments(shot, stage, job.frame));
        let view = View {
            origin: stage.origin,
            light: shot.light,
            frame: job.frame as u32,
        };
        let raised = spent.on(Work::Raise, || gpu.raise(still, &moments, view, quality))?;
        if send.send((job, raised)).is_err() {
            break;
        }
    }
    Ok(())
}

/// Poses frames and draws them without rays.
fn paint(
    gpu: &Gpu,
    painter: &Painter,
    spent: &Spent,
    jobs: &Receiver<Job>,
    send: &SyncSender<(Job, Clean)>,
) -> Result<(), String> {
    for job in jobs {
        let scene = &*job.scene;
        let scenery = scene.scenery.as_ref().ok_or("a scene without light")?;
        let moments = spent.on(Work::Pose, || moments(&scene.shot, &scene.stage, job.frame));
        let moment = moments.first().ok_or("a frame without moments")?;
        let view = View {
            origin: scene.stage.origin,
            light: scene.shot.light,
            frame: job.frame as u32,
        };
        let light = spent.on(Work::Raise, || {
            gpu.paint(painter, &scene.still, scenery, moment, &view)
        });
        if send.send((job, Clean::Painted(light))).is_err() {
            break;
        }
    }
    Ok(())
}

/// Puts frames of several painters back in order.
fn gathered(painters: &[Receiver<(Job, Clean)>], send: &SyncSender<(Job, Clean)>) {
    for painter in painters.iter().cycle() {
        let Ok(frame) = painter.recv() else { break };
        if send.send(frame).is_err() {
            break;
        }
    }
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
    denoiser: &Mutex<Denoiser>,
    posers: &[Receiver<(Job, Raised)>],
    send: &SyncSender<(Job, Noisy)>,
) -> Result<(), String> {
    let mut stays = denoiser.lock().map_err(|e| e.to_string())?.shares();
    let mut slots: Option<Slots> = None;
    for poser in posers.iter().cycle() {
        let Ok((job, raised)) = poser.recv() else {
            break;
        };
        let camera = job.scene.shot.camera;
        let area = (camera.width as usize, camera.height as usize);
        if stays && slots.as_ref().is_none_or(|slots| slots.area != area) {
            let mut denoiser = denoiser.lock().map_err(|e| e.to_string())?;
            slots = Slots::open(gpu, &mut denoiser, area)
                .inspect_err(|why| println!("frames go through the processor: {why}"))
                .ok();
            stays = slots.is_some();
        }
        let noisy = match &slots {
            Some(slots) => {
                let slot = slots.take()?;
                let sent = spent.on(Work::Trace, || gpu.trace_into(raised, &slot.place().noisy))?;
                Noisy::Placed(slot, sent)
            }
            None => Noisy::Sent(spent.on(Work::Trace, || gpu.trace(raised, true))?),
        };
        if send.send((job, noisy)).is_err() {
            break;
        }
    }
    Ok(())
}

fn cleaned(
    gpu: &Gpu,
    spent: &Spent,
    denoiser: &Mutex<Denoiser>,
    traced: &Receiver<(Job, Noisy)>,
    send: &SyncSender<(Job, Clean)>,
) -> Result<(), String> {
    for (job, noisy) in traced {
        let width = job.scene.shot.camera.width as usize;
        let light = match noisy {
            Noisy::Sent(traced) => {
                let work = [Work::Card, Work::Denoise];
                let light = spent.read(gpu, traced, work, |pixels| {
                    let mut denoiser = denoiser.lock().map_err(|e| e.to_string())?;
                    denoiser.clean(pixels, width)
                })??;
                Clean::Halves(light)
            }
            Noisy::Placed(slot, sent) => {
                spent.on(Work::Card, || gpu.wait_for(sent))?;
                let denoiser = denoiser.lock().map_err(|e| e.to_string())?;
                spent.on(Work::Denoise, || denoiser.clean_in(slot.place()))?;
                Clean::Placed(slot)
            }
        };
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
    fn write(&mut self, gpu: &Gpu, spent: &Spent, picture: Picture) -> Result<(), String> {
        let input = self.program.stdin.as_mut().ok_or("the encoder is closed")?;
        let Picture { planes, slot } = picture;
        let work = [Work::Planes, Work::Encode];
        spent
            .read(gpu, planes, work, |bytes| {
                drop(slot);
                input.write_all(bytes)
            })?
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
        let size = self.file.metadata().map_err(|e| e.to_string())?.len();
        let (name, frames) = (&scene.name, frame + 1);
        println!("clip {name} {frames} {spent:.1} s {size} bytes");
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
        let spent = Spent::default();
        assert!(read(&path, &spent).is_none() && path.exists());
        let old = std::time::SystemTime::now() - 2 * SETTLED;
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(old).unwrap();
        assert!(read(&path, &spent).is_none() && !path.exists());
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
