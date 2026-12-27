//! Traces light through a [`Stage`](crate::shot::Stage) on a video card with ray queries.
mod baked;
mod denoise;
mod develop;
mod finish;
mod raster;
mod reel;
mod shared;

use std::ops::Range;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use crate::assets::TexImage;
use crate::effects::Lying;
use crate::mesh::{Mesh, Triangles};
use crate::renderer::Camera;
use crate::shot::{self, Style};
use crate::weather::Weather;

pub use denoise::{Care, Denoiser, Device, Guides};
pub use develop::{Grade, Rgb, develop, filtered};
pub use finish::{Finisher, Light};
pub use reel::{Reel, moments};

/// Radius of the sun on the sky, wider than the real one for softer edges of shadows.
const SUN_RADIUS_DEGREES: f32 = 0.8;
/// Samples that one pass takes at most, so that a long picture does not look like a hang.
const SAMPLES_AT_ONCE: u32 = 64;
/// Side of a workgroup of the shader, in pixels.
const GROUP: u32 = 8;
/// How long one pass may hold a card that also draws the desktop.
const SHORT_PASS: Duration = Duration::from_millis(5);
/// The haze is thickest this many blocks under the first camera.
const HAZE_DEPTH: f32 = 4.0;

/// Bits of things by the rays that meet them: those to a light, and all others.
const SHADES: u8 = 1;
const SEEN: u8 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Params {
    eye: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    forward: [f32; 4],
    sun: [f32; 4],
    sun_color: [f32; 4],
    zenith: [f32; 4],
    horizon: [f32; 4],
    weather: [f32; 4],
    size: [u32; 2],
    first: u32,
    bounces: u32,
    lamps: u32,
    haze: f32,
    floor: f32,
    row: u32,
    frame: u32,
    flashes: u32,
    looks: u32,
    samples: u32,
    end: u32,
    second: f32,
    flash: f32,
    cover: f32,
    lens: f32,
    focus: f32,
    relief: f32,
    pad: f32,
}

/// Sums over the samples of one pixel, as the shader leaves them.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Pixel {
    /// Scattered light without the colour of the surface, and the distance.
    pub lit: [f32; 4],
    /// Sky, haze and lamps, and how many rays the colour and the normal are summed over.
    pub plain: [f32; 4],
    /// Colour of the surface, and how many samples met one.
    pub albedo: [f32; 4],
    pub normal: [f32; 4],
    /// Finished light, and how many samples there are.
    pub exact: [f32; 4],
}

/// Light, colour and normal of a pixel as half floats, each with an empty fourth number.
pub type Slim = [u16; 12];

/// Pixels that one group of the slimming shader takes.
const SLIM_GROUP: u64 = 256;

/// A frame on its way from the card.
pub struct Traced {
    out: wgpu::Buffer,
    sent: Option<wgpu::SubmissionIndex>,
    mapped: Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// How much work goes into a picture.
#[derive(Debug, Clone, Copy)]
pub struct Quality {
    pub samples: u32,
    pub bounces: u32,
    /// More rays for each sample that only look at colours and normals, which steadies them for
    /// the neural filter.
    pub looks: u32,
}

impl Quality {
    /// A look at the frame within seconds; the filter hides most of the noise.
    pub const DRAFT: Self = Self {
        samples: 8,
        bounces: 2,
        looks: 0,
    };
    pub const FINAL: Self = Self {
        samples: 256,
        bounces: 5,
        looks: 0,
    };
}

/// What stands before the camera while a part of a frame gathers light.
pub struct Moment {
    pub camera: Camera,
    pub moving: Vec<Mesh>,
    /// How many triangles of [`Lying`] are there, see [`Lying::by`].
    pub lying: [usize; 2],
}

/// What all moments of a frame share.
pub struct View {
    /// The place of the world that the meshes count from.
    pub origin: [f64; 3],
    pub light: shot::Light,
    pub weather: Weather,
    /// The second of the clip.
    pub second: f32,
    /// How bright a lightning is now.
    pub flash: f32,
    pub optics: Optics,
    /// Each frame scatters its rays in its own way.
    pub frame: u32,
}

/// What a camera and a surface do for a [`Style`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Optics {
    /// Radius of the opening of the lens in blocks; 0 keeps everything sharp.
    lens: f32,
    /// How many blocks ahead things are sharp.
    focus: f32,
    /// How strongly the texels of a face stand out of it.
    relief: f32,
}

impl Optics {
    pub fn new(style: Style, focus: Option<f64>) -> Self {
        let (lens, relief) = match style {
            Style::Game => (0.0, 0.0),
            Style::Cinema => (0.010, 1.0),
            Style::Real => (0.0, 1.8),
        };
        Self {
            lens: if focus.is_some() { lens } else { 0.0 },
            focus: focus.unwrap_or(1.0).max(0.1) as f32,
            relief,
        }
    }
}

impl View {
    pub fn of(shot: &shot::Shot, origin: [f64; 3], frame: usize) -> Self {
        let moment = frame * shot.shutter.moments;
        let second = shot.second_at(moment);
        Self {
            origin,
            light: shot.light,
            weather: shot.weather,
            second: second as f32,
            flash: shot.strikes.iter().map(|strike| strike.power(second)).sum(),
            optics: Optics::new(shot.style, shot.focus_at(moment)),
            frame: frame as u32,
        }
    }
}

/// Triangles on the card.
#[derive(Clone)]
struct Built {
    blas: wgpu::Blas,
    /// How many of the surfaces have no holes; the rest follow them.
    solid: u32,
}

/// Corners of triangles on the card, those without holes and those with them.
struct Corners {
    buffers: [wgpu::Buffer; 2],
    counts: [u32; 2],
}

/// Triangles without holes and those with them, each in several pieces.
type Pieces<'a> = [Vec<&'a Triangles>; 2];

/// How many states of what lies still are kept; frames in work differ by a few at most.
const LYING_KEPT: usize = 8;

/// A frame whose triangles are on the card, ready to be traced.
pub struct Raised {
    pixels: wgpu::Buffer,
    moments: Vec<(Range<u32>, Gathering)>,
}

/// One moment of a [`Raised`] frame.
struct Gathering {
    params: Params,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    slimming: wgpu::ComputePipeline,
    /// Whether the desktop is likely drawn by this very card.
    shared: bool,
    pub name: String,
}

/// What stays on the card from frame to frame.
pub struct Still {
    terrain: Built,
    clouds: Built,
    /// The same two as triangles to draw.
    drawn: [Corners; 2],
    lamps: Vec<[f32; 8]>,
    surfaces: wgpu::Buffer,
    /// Numbers of the first surfaces of the clouds, of what lies still and of a frame.
    after: [u32; 3],
    lying: Corners,
    lying_built: Mutex<Vec<([usize; 2], Built)>>,
    images: wgpu::Buffer,
    texels: wgpu::Buffer,
}

impl Gpu {
    pub fn open() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            .into_iter()
            .filter(|a| {
                a.features()
                    .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
            })
            .min_by_key(|a| match a.get_info().device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::VirtualGpu => 2,
                wgpu::DeviceType::Other | wgpu::DeviceType::Cpu => 3,
            })
            .ok_or("no Vulkan device can trace rays (VK_KHR_ray_query)")?;
        // SAFETY: ray queries are the one experimental feature in use, and the shader keeps to
        // their rules: every query is initialized before it proceeds.
        let experimental = unsafe { wgpu::ExperimentalFeatures::enabled() };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
            required_limits: adapter.limits(),
            experimental_features: experimental,
            ..Default::default()
        }))
        .map_err(|e| format!("open the video card: {e}"))?;
        let pipeline = |label, code: &str| {
            let source = wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            };
            // SAFETY: the shaders are ours. They index buffers by numbers made here for those very
            // buffers, their loops count to a limit or end with the ray, a query is asked only in
            // the order its rules allow, and `trace` lets no ray through that is not a number.
            let module = unsafe {
                device.create_shader_module_trusted(source, wgpu::ShaderRuntimeChecks::unchecked())
            };
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Ok(Self {
            pipeline: pipeline("trace", include_str!("trace.wgsl")),
            slimming: pipeline("slim", include_str!("slim.wgsl")),
            device,
            queue,
            shared: adapter.get_info().device_type != wgpu::DeviceType::DiscreteGpu,
            name: adapter.get_info().name,
        })
    }

    fn storage(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        // A binding cannot be empty.
        let padded = if bytes.is_empty() { &[0; 256] } else { bytes };
        self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some(label),
            contents: padded,
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    /// A buffer of several parts one after another.
    fn filled(&self, label: &str, usage: wgpu::BufferUsages, parts: &[&[u8]]) -> wgpu::Buffer {
        let size: usize = parts.iter().map(|part| part.len()).sum();
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size as u64,
            usage,
            mapped_at_creation: true,
        });
        let mut view = buffer
            .get_mapped_range_mut(..)
            .expect("a new buffer is mapped");
        let mut at = 0;
        for part in parts {
            view.slice(at..at + part.len()).copy_from_slice(part);
            at += part.len();
        }
        drop(view);
        buffer.unmap();
        buffer
    }

    fn corners(&self, pieces: &Pieces) -> Corners {
        Corners {
            buffers: pieces.each_ref().map(|part| {
                let parts: Vec<&[u8]> = part
                    .iter()
                    .map(|piece| bytemuck::cast_slice(&piece.corners))
                    .collect();
                let usage = wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::VERTEX;
                self.filled("corners", usage, &parts)
            }),
            counts: pieces.each_ref().map(|part| count(part)),
        }
    }

    /// Sorts the first `counts` triangles for rays.
    fn build(&self, corners: &Corners, counts: [u32; 2]) -> Built {
        let flags = [
            wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION,
        ];
        let sizes: Vec<_> = counts
            .iter()
            .zip(flags)
            .map(|(count, flags)| wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: count * 3,
                index_format: None,
                index_count: None,
                flags,
            })
            .collect();
        let blas = self.device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: None,
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: sizes.clone(),
            },
        );
        let geometry =
            sizes
                .iter()
                .zip(&corners.buffers)
                .map(|(size, corners)| wgpu::BlasTriangleGeometry {
                    size,
                    vertex_buffer: corners,
                    first_vertex: 0,
                    vertex_stride: 12,
                    index_buffer: None,
                    first_index: None,
                    transform_buffer: None,
                    transform_buffer_offset: None,
                });
        let entry = wgpu::BlasBuildEntry {
            blas: &blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(geometry.collect()),
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures([&entry], []);
        self.queue.submit([encoder.finish()]);
        drop(entry);
        Built {
            blas,
            solid: counts[0],
        }
    }

    /// Puts on the card what a clip needs from its first frame to its last.
    pub fn keep(
        &self,
        terrain: &Mesh,
        clouds: &Mesh,
        lying: &Lying,
        images: &[Arc<TexImage>],
    ) -> Still {
        let nothing = nothing();
        let raise = |corners: &Corners| self.build(corners, corners.counts);
        let ground = pieces(std::slice::from_ref(terrain), &nothing);
        let sky = pieces(std::slice::from_ref(clouds), &nothing);
        let still = [
            vec![&nothing, &lying.mesh.solid],
            vec![&nothing, &lying.mesh.pierced],
        ];
        let mut after = [0; 3];
        let mut surfaces: Vec<&[u8]> = Vec::new();
        let mut total = 0;
        for (first, part) in after.iter_mut().zip([&ground, &sky, &still]) {
            total += part.iter().map(|part| count(part)).sum::<u32>();
            *first = total;
            surfaces.extend(part.iter().flatten().map(|piece| as_bytes(piece)));
        }
        let (table, texels) = pack(images);
        let [ground, sky] = [&ground, &sky].map(|part| self.corners(part));
        Still {
            terrain: raise(&ground),
            clouds: raise(&sky),
            drawn: [ground, sky],
            lamps: lamps(std::slice::from_ref(terrain)),
            surfaces: self.filled("surfaces", wgpu::BufferUsages::STORAGE, &surfaces),
            after,
            lying: self.corners(&still),
            lying_built: Mutex::default(),
            images: self.storage("images", bytemuck::cast_slice(&table)),
            texels: self.storage("texels", bytemuck::cast_slice(&texels)),
        }
    }

    /// What lies still in one state, from one moment to the next mostly the same.
    fn lying(&self, still: &Still, counts: [usize; 2]) -> Result<Built, String> {
        let mut known = still.lying_built.lock().map_err(|e| e.to_string())?;
        if let Some((_, built)) = known.iter().find(|(of, _)| *of == counts) {
            return Ok(built.clone());
        }
        let built = Built {
            solid: still.lying.counts[0],
            ..self.build(&still.lying, counts.map(|n| n as u32 + 1))
        };
        if known.len() == LYING_KEPT {
            known.remove(0);
        }
        known.push((counts, built.clone()));
        Ok(built)
    }

    /// Puts the triangles of a frame on the card; several frames may be raised at once.
    pub fn raise(
        &self,
        still: &Still,
        moments: &[Moment],
        view: View,
        quality: Quality,
    ) -> Result<Raised, String> {
        let camera = moments.first().ok_or("a frame without moments")?.camera;
        let count = u64::from(camera.width) * u64::from(camera.height);
        let pixels = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixels"),
            size: count * size_of::<Pixel>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let share = |moment: usize| {
            (u64::from(quality.samples) * moment as u64 / moments.len() as u64) as u32
        };
        let shares = moments
            .iter()
            .enumerate()
            .map(|(i, moment)| (share(i)..share(i + 1), moment));
        let moments = shares
            .filter(|(samples, _)| !samples.is_empty())
            .map(|(samples, moment)| {
                let ready = self.prepare(still, moment, &view, quality, &pixels)?;
                Ok((samples, ready))
            })
            .collect::<Result<_, String>>()?;
        Ok(Raised { pixels, moments })
    }

    fn prepare(
        &self,
        still: &Still,
        moment: &Moment,
        view: &View,
        quality: Quality,
        pixels: &wgpu::Buffer,
    ) -> Result<Gathering, String> {
        let nothing = nothing();
        let mut bodies = pieces(&moment.moving, &nothing);
        let shining = some(&moment.moving, |mesh| &mesh.shining);
        bodies[1].extend(&shining);
        let shining = count(&shining);
        let mut lamps = lamps(&moment.moving);
        let flashes = lamps.len();
        lamps.extend(&still.lamps);

        let mut world = World::new(&self.device);
        world.put(&still.terrain, SHADES | SEEN);
        world.put(&still.clouds, SEEN);
        world.put(&self.lying(still, moment.lying)?, SHADES | SEEN);
        let corners = self.corners(&bodies);
        let shading = [corners.counts[0], corners.counts[1] - shining];
        world.put(&self.build(&corners, corners.counts), SEEN);
        world.put(&self.build(&corners, shading), SHADES);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures([], [&world.tlas]);
        self.queue.submit([encoder.finish()]);
        let bases = self.bases(still, &world);

        let mut params = params(moment.camera, view);
        params.bounces = quality.bounces;
        params.looks = quality.looks;
        params.samples = quality.samples;
        params.lamps = lamps.len() as u32;
        params.flashes = flashes as u32;
        params.frame = view.frame;
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let surfaces: Vec<&[u8]> = bodies
            .iter()
            .flatten()
            .map(|piece| as_bytes(piece))
            .collect();
        let surfaces = self.filled("moving", wgpu::BufferUsages::STORAGE, &surfaces);
        let lamps = self.storage("lamps", bytemuck::cast_slice(&lamps));
        let group = self.group(
            &self.pipeline,
            [
                uniform.as_entire_binding(),
                world.tlas.as_binding(),
                still.surfaces.as_entire_binding(),
                still.images.as_entire_binding(),
                still.texels.as_entire_binding(),
                lamps.as_entire_binding(),
                bases.as_entire_binding(),
                pixels.as_entire_binding(),
                surfaces.as_entire_binding(),
            ],
        );
        Ok(Gathering {
            params,
            uniform,
            group,
        })
    }

    /// Binds resources in the order the shader numbers them.
    fn group<const N: usize>(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bound: [wgpu::BindingResource; N],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = (0..)
            .zip(bound)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// The light that reaches each pixel, summed over the samples that the moments share.
    /// It is still on its way when this returns; [`Self::receive`] waits for it.
    pub fn trace(&self, frame: Raised, slim: bool) -> Result<Traced, String> {
        let pixels = self.light_up(frame)?;
        Ok(if slim {
            self.send(&self.slimmed(&pixels))
        } else {
            self.send(&pixels)
        })
    }

    /// Leaves a [`Slim`] for each pixel in a buffer on the card, once the submission is done.
    fn trace_into(
        &self,
        frame: Raised,
        slim: &wgpu::Buffer,
    ) -> Result<Option<wgpu::SubmissionIndex>, String> {
        let pixels = self.light_up(frame)?;
        Ok(self.slim(&pixels, slim))
    }

    fn light_up(&self, frame: Raised) -> Result<wgpu::Buffer, String> {
        for (samples, moment) in frame.moments {
            self.gather(moment, samples)?;
        }
        Ok(frame.pixels)
    }

    /// Adds the light of some samples, all taken at one moment, to the pixels.
    fn gather(&self, moment: Gathering, samples: Range<u32>) -> Result<(), String> {
        let Gathering {
            mut params,
            uniform,
            group,
        } = moment;
        let [columns, rows] = params.size.map(|side| side.div_ceil(GROUP));
        let pass = |params: &Params, rows: u32| {
            self.queue
                .write_buffer(&uniform, 0, bytemuck::bytes_of(params));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(columns, rows, 1);
            }
            self.queue.submit([encoder.finish()]);
        };
        if !self.shared {
            for first in samples.clone().step_by(SAMPLES_AT_ONCE as usize) {
                params.first = first;
                params.end = (first + SAMPLES_AT_ONCE).min(samples.end);
                pass(&params, rows);
            }
            return Ok(());
        }
        let mut band = 1;
        for sample in samples {
            (params.first, params.end) = (sample, sample + 1);
            let mut row = 0;
            while row < rows {
                params.row = row * GROUP;
                let height = band.min(rows - row);
                let start = Instant::now();
                pass(&params, height);
                self.wait()?;
                let spent = start.elapsed();
                std::thread::sleep(spent);
                row += height;
                band = if spent > SHORT_PASS {
                    (band / 2).max(1)
                } else {
                    band + 1
                };
            }
        }
        Ok(())
    }

    fn wait(&self) -> Result<(), String> {
        self.wait_for(None)
    }

    /// Waits for one submission, or for everything the card has been told to do.
    fn wait_for(&self, sent: Option<wgpu::SubmissionIndex>) -> Result<(), String> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: sent,
                timeout: None,
            })
            .map(|_| ())
            .map_err(|e| format!("the video card stopped: {e}"))
    }

    /// Sends a buffer to the processor without waiting for it.
    fn send(&self, from: &wgpu::Buffer) -> Traced {
        let out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: from.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(from, 0, &out, 0, from.size());
        let sent = self.queue.submit([encoder.finish()]);
        let (done, mapped) = std::sync::mpsc::channel();
        out.map_async(wgpu::MapMode::Read, .., move |result| {
            // The receiver is gone when nobody wants the frame any more.
            let _ = done.send(result);
        });
        Traced { out, sent, mapped }
    }

    /// The pixels of a frame, as soon as the card is done with it: [`Slim`] or [`Pixel`], as asked
    /// of [`Self::trace`].
    pub fn receive<T: Pod>(&self, traced: Traced) -> Result<Vec<T>, String> {
        self.read(traced, |bytes| bytemuck::cast_slice(bytes).to_vec())
    }

    /// Lets `look` see what the card has sent, without a copy.
    pub fn read<R>(&self, traced: Traced, look: impl FnOnce(&[u8]) -> R) -> Result<R, String> {
        self.wait_for(traced.sent)?;
        traced
            .mapped
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("read the picture back: {e}"))?;
        let view = traced.out.get_mapped_range(..).map_err(|e| e.to_string())?;
        Ok(look(&view))
    }

    /// The part of the pixels that the neural filter reads.
    fn slimmed(&self, pixels: &wgpu::Buffer) -> wgpu::Buffer {
        let count = pixels.size() / size_of::<Pixel>() as u64;
        let slim = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slim"),
            size: count * size_of::<Slim>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.slim(pixels, &slim);
        slim
    }

    fn slim(&self, pixels: &wgpu::Buffer, slim: &wgpu::Buffer) -> Option<wgpu::SubmissionIndex> {
        let count = pixels.size() / size_of::<Pixel>() as u64;
        let group = self.group(
            &self.slimming,
            [pixels, slim].map(wgpu::Buffer::as_entire_binding),
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.slimming);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(count.div_ceil(SLIM_GROUP) as u32, 1, 1);
        }
        self.queue.submit([encoder.finish()])
    }
}

/// The parts of the scene that rays meet, with how many solid triangles each has.
struct World {
    tlas: wgpu::Tlas,
    solid: Vec<u32>,
}

impl World {
    /// Terrain, clouds, what lies still, what moves, and the part of it that casts shadows.
    const PARTS: u32 = 5;

    fn new(device: &wgpu::Device) -> Self {
        let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None,
            max_instances: Self::PARTS,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        Self {
            tlas,
            solid: Vec::new(),
        }
    }

    fn put(&mut self, part: &Built, mask: u8) {
        let place = self.solid.len();
        let mut instance = wgpu::TlasInstance::from_blas_untransformed(&part.blas);
        instance.custom_data = place as u32;
        instance.mask = mask;
        self.tlas[place] = Some(instance);
        self.solid.push(part.solid);
    }
}

/// A triangle that no ray meets, since neither geometry nor bindings can be empty.
fn nothing() -> Triangles {
    Triangles {
        corners: vec![[[0.0; 3]; 3]],
        surfaces: vec![Zeroable::zeroed()],
    }
}

/// One kind of triangles of all meshes that have it.
fn some(meshes: &[Mesh], of: fn(&Mesh) -> &Triangles) -> Vec<&Triangles> {
    let parts = meshes.iter().map(of);
    parts.filter(|part| !part.corners.is_empty()).collect()
}

fn pieces<'a>(meshes: &'a [Mesh], nothing: &'a Triangles) -> Pieces<'a> {
    let part = |of| {
        let mut found = some(meshes, of);
        if found.is_empty() {
            found.push(nothing);
        }
        found
    };
    [part(|mesh| &mesh.solid), part(|mesh| &mesh.pierced)]
}

fn count(part: &[&Triangles]) -> u32 {
    part.iter().map(|piece| piece.corners.len() as u32).sum()
}

fn as_bytes(piece: &Triangles) -> &[u8] {
    bytemuck::cast_slice(&piece.surfaces)
}

fn lamps(meshes: &[Mesh]) -> Vec<[f32; 8]> {
    meshes
        .iter()
        .flat_map(|mesh| &mesh.lamps)
        .map(|lamp| {
            let ([x, y, z], [r, g, b]) = (lamp.center, lamp.color);
            [x, y, z, 0.0, r, g, b, 0.0]
        })
        .collect()
}

/// All textures one after another, and where each of them starts.
fn pack(images: &[Arc<TexImage>]) -> (Vec<[u32; 4]>, Vec<[u8; 4]>) {
    let mut table = Vec::with_capacity(images.len());
    let mut texels = Vec::new();
    for image in images {
        table.push([texels.len() as u32, image.w as u32, image.h as u32, 0]);
        texels.extend(image.pix.iter().map(|t| [t.r, t.g, t.b, t.a]));
    }
    (table, texels)
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t.clamp(0.0, 1.0))
}

/// Puddles and snow lie in the same places after so many blocks.
const PATTERN: f64 = 4096.0;

fn params(camera: Camera, view: &View) -> Params {
    let View {
        origin,
        light,
        weather,
        ..
    } = *view;
    let (_, basis) = camera.basis_echo();
    let scaled = |v: [f64; 3], by: f64| {
        let [x, y, z] = v.map(|c| (c * by) as f32);
        [x, y, z, 0.0]
    };
    let eye: [f64; 3] = std::array::from_fn(|i| basis.eye[i] - origin[i]);
    let [yaw, height] = light.sun.map(f64::to_radians);
    let sun = [
        (-yaw.sin() * height.cos()) as f32,
        height.sin() as f32,
        (yaw.cos() * height.cos()) as f32,
        SUN_RADIUS_DEGREES.to_radians().cos(),
    ];
    let day = (sun[1] / 0.5).clamp(0.0, 1.0);
    let with = |[r, g, b]: [f32; 3], by: f32| [r * by, g * by, b * by, 0.0];
    let up = (sun[1] * 12.0).clamp(0.0, 1.0);
    // Fair clouds leave the sun alone, a whole cover hides it.
    let part = ((weather.clouds - 0.45) / 0.5).clamp(0.0, 1.0);
    let covered = part * part * (3.0 - 2.0 * part);
    let grey = |clear: [f32; 3], under: [f32; 3]| {
        mix(clear, under, covered).map(|v| v * (1.0 - 0.8 * weather.dark))
    };
    let through = (1.0 - covered) * (1.0 - weather.dark);
    let above = grey(
        mix([0.16, 0.22, 0.44], [0.16, 0.40, 1.0], day),
        mix([0.14, 0.16, 0.2], [0.50, 0.55, 0.62], day),
    );
    let [r, g, b, _] = with(above, 1.9);
    Params {
        eye: scaled(eye, 1.0),
        right: scaled(basis.right, basis.half_w),
        up: scaled(basis.up, basis.half_h),
        forward: scaled(basis.forward, 1.0),
        sun,
        sun_color: with(
            mix([1.0, 0.42, 0.16], [1.0, 0.82, 0.58], day),
            15.0 * up * through,
        ),
        zenith: [r, g, b, weather.rain],
        horizon: with(
            grey(
                mix([1.0, 0.55, 0.32], [0.62, 0.80, 1.0], day),
                mix([0.26, 0.25, 0.27], [0.60, 0.65, 0.70], day),
            ),
            1.9,
        ),
        weather: [
            weather.wet,
            weather.white,
            origin[0].rem_euclid(PATTERN) as f32,
            origin[2].rem_euclid(PATTERN) as f32,
        ],
        size: [camera.width, camera.height],
        first: 0,
        bounces: 0,
        lamps: 0,
        haze: light.haze,
        floor: eye[1] as f32 + HAZE_DEPTH,
        row: 0,
        frame: 0,
        flashes: 0,
        looks: 0,
        samples: 0,
        end: 0,
        second: view.second,
        flash: view.flash,
        cover: weather.clouds,
        lens: view.optics.lens,
        focus: view.optics.focus,
        relief: view.optics.relief,
        pad: 0.0,
    }
}
