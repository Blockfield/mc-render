//! Traces light through a [`Stage`](crate::shot::Stage) on a video card with ray queries.
mod denoise;
mod develop;

use std::ops::Range;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use crate::assets::TexImage;
use crate::mesh::{Mesh, Surface, Triangles};
use crate::renderer::Camera;
use crate::shot::Light;

pub use denoise::Denoiser;
pub use develop::{Rgb, develop, filtered};

/// Radius of the sun on the sky, wider than the real one for softer edges of shadows.
const SUN_RADIUS_DEGREES: f32 = 0.8;
/// Frames between two waits for the card, so that a long picture does not look like a hang.
const SAMPLES_AT_ONCE: u32 = 16;
/// Side of a workgroup of the shader, in pixels.
const GROUP: u32 = 8;
/// How long one pass may hold a card that also draws the desktop.
const SHORT_PASS: Duration = Duration::from_millis(5);
/// The haze is thickest this many blocks under the first camera.
const HAZE_DEPTH: f32 = 4.0;

/// Bits of things by the rays that meet them; rays to a light ask for the first one alone.
const SHADES: u8 = 1;
const SEEN_ONLY: u8 = 2;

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
    size: [u32; 2],
    sample: u32,
    bounces: u32,
    lamps: u32,
    haze: f32,
    floor: f32,
    row: u32,
    frame: u32,
    flashes: u32,
    pad: [u32; 2],
}

/// Sums over the samples of one pixel, as the shader leaves them.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Pixel {
    /// Scattered light without the colour of the surface, and the distance.
    pub lit: [f32; 4],
    /// Sky, haze and lamps.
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
}

impl Quality {
    /// A look at the frame within seconds; the filter hides most of the noise.
    pub const DRAFT: Self = Self {
        samples: 8,
        bounces: 2,
    };
    pub const FINAL: Self = Self {
        samples: 256,
        bounces: 5,
    };
}

/// What stands before the camera while a part of a frame gathers light.
pub struct Moment {
    pub camera: Camera,
    pub moving: Mesh,
}

/// What all moments of a frame share.
pub struct View {
    /// The place of the world that the meshes count from.
    pub origin: [f64; 3],
    pub light: Light,
    /// Each frame scatters its rays in its own way.
    pub frame: u32,
}

/// Triangles on the card.
struct Built {
    blas: wgpu::Blas,
    /// How many of the surfaces have no holes; the rest follow them.
    solid: u32,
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
    lamps: Vec<[f32; 8]>,
    surfaces: wgpu::Buffer,
    /// Numbers of the first surfaces of the clouds and of a frame.
    after: [u32; 2],
    images: wgpu::Buffer,
    texels: wgpu::Buffer,
    image_count: usize,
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
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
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

    fn build(&self, mesh: &Mesh) -> (Built, Vec<Surface>) {
        let nothing = Triangles {
            corners: vec![[[0.0; 3]; 3]],
            surfaces: vec![Zeroable::zeroed()],
        };
        let or_nothing = |part: &'_ Triangles| {
            if part.corners.is_empty() {
                nothing.clone()
            } else {
                part.clone()
            }
        };
        let parts = [or_nothing(&mesh.solid), or_nothing(&mesh.pierced)];
        let flags = [
            wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION,
        ];
        let sizes: Vec<_> = parts
            .iter()
            .zip(flags)
            .map(|(part, flags)| wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: part.corners.len() as u32 * 3,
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
        let buffers = parts.each_ref().map(|part| {
            self.device.create_buffer_init(&BufferInitDescriptor {
                label: Some("corners"),
                contents: bytemuck::cast_slice(&part.corners),
                usage: wgpu::BufferUsages::BLAS_INPUT,
            })
        });
        let geometry =
            sizes
                .iter()
                .zip(&buffers)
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
        let [solid, pierced] = parts;
        let built = Built {
            blas,
            solid: solid.surfaces.len() as u32,
        };
        (built, [solid.surfaces, pierced.surfaces].concat())
    }

    pub fn keep(&self, terrain: &Mesh, clouds: &Mesh) -> Still {
        let lamps = lamps(terrain);
        let (terrain, mut surfaces) = self.build(terrain);
        let (clouds, more) = self.build(clouds);
        let first = surfaces.len();
        surfaces.extend(more);
        let (images, texels) = self.textures(&[]);
        Still {
            terrain,
            clouds,
            surfaces: self.storage("surfaces", bytemuck::cast_slice(&surfaces)),
            after: [first as u32, surfaces.len() as u32],
            images,
            texels,
            image_count: 0,
            lamps,
        }
    }

    fn textures(&self, images: &[Arc<TexImage>]) -> (wgpu::Buffer, wgpu::Buffer) {
        let (table, texels) = pack(images);
        (
            self.storage("images", bytemuck::cast_slice(&table)),
            self.storage("texels", bytemuck::cast_slice(&texels)),
        )
    }

    /// One frame: the light that reaches each pixel, summed over the samples that its moments share.
    /// It is still on its way when this returns; [`Self::receive`] waits for it.
    pub fn trace(
        &self,
        still: &mut Still,
        moments: &[Moment],
        images: &[Arc<TexImage>],
        view: View,
        quality: Quality,
        slim: bool,
    ) -> Result<Traced, String> {
        if still.image_count != images.len() {
            (still.images, still.texels) = self.textures(images);
            still.image_count = images.len();
        }
        let camera = moments.first().ok_or("a frame without moments")?.camera;
        let count = u64::from(camera.width) * u64::from(camera.height);
        let bytes = count * size_of::<Pixel>() as u64;
        let pixels = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixels"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let share = |moment: usize| {
            (u64::from(quality.samples) * moment as u64 / moments.len() as u64) as u32
        };
        for (i, moment) in moments.iter().enumerate() {
            let samples = share(i)..share(i + 1);
            if !samples.is_empty() {
                self.gather(still, moment, &view, quality.bounces, samples, &pixels)?;
            }
        }
        Ok(if slim {
            self.send(&self.slimmed(&pixels))
        } else {
            self.send(&pixels)
        })
    }

    /// Adds the light of some samples, all taken at one moment, to `pixels`.
    fn gather(
        &self,
        still: &Still,
        moment: &Moment,
        view: &View,
        bounces: u32,
        samples: Range<u32>,
        pixels: &wgpu::Buffer,
    ) -> Result<(), String> {
        let mut lamps = lamps(&moment.moving);
        let flashes = lamps.len();
        lamps.extend(&still.lamps);
        let (moving, surfaces) = self.build(&moment.moving);
        let mut world = self.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None,
            max_instances: 3,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let [clouds_first, moving_first] = still.after;
        let parts = [
            (&still.terrain, SHADES, 0),
            (&still.clouds, SEEN_ONLY, clouds_first),
            (&moving, SHADES, moving_first),
        ];
        let mut bases = Vec::new();
        for (i, (built, mask, first)) in parts.into_iter().enumerate() {
            let mut instance = wgpu::TlasInstance::from_blas_untransformed(&built.blas);
            instance.custom_data = i as u32;
            instance.mask = mask;
            world[i] = Some(instance);
            bases.extend([first, first + built.solid]);
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures([], [&world]);
        self.queue.submit([encoder.finish()]);

        let camera = moment.camera;
        let mut params = params(camera, view.origin, view.light);
        params.bounces = bounces;
        params.lamps = lamps.len() as u32;
        params.flashes = flashes as u32;
        params.frame = view.frame;

        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let surfaces = self.storage("moving", bytemuck::cast_slice(&surfaces));
        let lamps = self.storage("lamps", bytemuck::cast_slice(&lamps));
        let bases = self.storage("bases", bytemuck::cast_slice(&bases));
        let bound = [
            uniform.as_entire_binding(),
            world.as_binding(),
            still.surfaces.as_entire_binding(),
            still.images.as_entire_binding(),
            still.texels.as_entire_binding(),
            lamps.as_entire_binding(),
            bases.as_entire_binding(),
            pixels.as_entire_binding(),
            surfaces.as_entire_binding(),
        ];
        let entries: Vec<_> = (0..)
            .zip(bound)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let columns = camera.width.div_ceil(GROUP);
        let rows = camera.height.div_ceil(GROUP);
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
        let mut band = 1;
        for sample in samples {
            params.sample = sample;
            if self.shared {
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
            } else {
                pass(&params, rows);
                if sample % SAMPLES_AT_ONCE == SAMPLES_AT_ONCE - 1 {
                    self.wait()?;
                }
            }
        }
        Ok(())
    }

    fn wait(&self) -> Result<(), String> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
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
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: traced.sent,
                timeout: None,
            })
            .map_err(|e| format!("the video card stopped: {e}"))?;
        traced
            .mapped
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("read the picture back: {e}"))?;
        let view = traced.out.get_mapped_range(..).map_err(|e| e.to_string())?;
        Ok(bytemuck::cast_slice(&view).to_vec())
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
        let entries = [pixels, &slim].map(wgpu::Buffer::as_entire_binding);
        let entries: Vec<_> = (0..)
            .zip(entries)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.slimming.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.slimming);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(count.div_ceil(SLIM_GROUP) as u32, 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        slim
    }
}

fn lamps(mesh: &Mesh) -> Vec<[f32; 8]> {
    mesh.lamps
        .iter()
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

fn params(camera: Camera, origin: [f64; 3], light: Light) -> Params {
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
    Params {
        eye: scaled(eye, 1.0),
        right: scaled(basis.right, basis.half_w),
        up: scaled(basis.up, basis.half_h),
        forward: scaled(basis.forward, 1.0),
        sun,
        sun_color: with(mix([1.0, 0.42, 0.16], [1.0, 0.82, 0.58], day), 15.0 * up),
        zenith: with(mix([0.16, 0.22, 0.44], [0.16, 0.40, 1.0], day), 1.9),
        horizon: with(mix([1.0, 0.55, 0.32], [0.62, 0.80, 1.0], day), 1.9),
        size: [camera.width, camera.height],
        sample: 0,
        bounces: 0,
        lamps: 0,
        haze: light.haze,
        floor: eye[1] as f32 + HAZE_DEPTH,
        row: 0,
        frame: 0,
        flashes: 0,
        pad: [0; 2],
    }
}
