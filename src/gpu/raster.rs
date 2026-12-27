//! Draws a scene without rays, close to how rays would show it: the sun through maps of depth, and all
//! other light from probes that rays fill once for a place.
use bytemuck::{Pod, Zeroable};

use super::baked::{Baked, Brick, SIZE, Setting};
use super::{
    Corners, Gpu, Moment, Params, SEEN, SHADES, Still, View, World, as_bytes, lamps, nothing,
    params, pieces, some,
};
use crate::mesh::{GLASS, Mesh, PUFF, Point, Triangles, WATER, cross, dot};
use crate::shot::{Shaders, Shot};

const COLOUR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Samples of one pixel along the edges of triangles.
const EDGES: u32 = 4;
/// Texels along a side of a map of shadows.
const MAP: u32 = 4096;
/// Half the side of the near and of the far map, and how deep they are, in blocks.
const REACH: [f32; 2] = [56.0, 320.0];
const DEEP: f32 = 700.0;
/// Step between probes and how many there are, near and far.
pub const LATTICES: [(f32, [u32; 3]); 2] = [(1.0, [96, 40, 96]), (4.0, [96, 24, 96])];
/// Probes of one brick, which the light is baked and kept by.
pub const BRICK: [u32; 3] = [16, 8, 16];
const RAYS: u32 = 64;
const BOUNCES: u32 = 2;
/// Bricks that one pass fills.
const BRICKS_AT_ONCE: usize = 8;
/// Rows of groups that pack a picture.
const PACKED_ROWS: u32 = 64;
/// How far ahead of the camera and above it a shot has its middle, in blocks.
const AHEAD: f64 = 24.0;
const ABOVE: f64 = 8.0;
/// The size of a probe for the shader.
pub const PROBE: u64 = 48;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Lattice {
    first: Point,
    step: f32,
    count: [u32; 3],
    /// The number of its first probe.
    from: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Place {
    first: Point,
    step: f32,
    /// The number of its first probe.
    from: u32,
    /// What its rays are shuffled by: the same light comes out wherever the lattice starts.
    seed: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Baking {
    places: [Place; BRICKS_AT_ONCE],
    count: u32,
    rays: u32,
    pad: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Painting {
    sunward: [[[f32; 4]; 4]; 2],
    texels: [f32; 4],
    lattices: [Lattice; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Corner {
    at: Point,
    surface: u32,
}

/// The ways to draw triangles.
pub struct Painter {
    layout: wgpu::BindGroupLayout,
    baking: wgpu::ComputePipeline,
    packing: wgpu::ComputePipeline,
    /// Triangles without holes and with them, near and far.
    shades: [[wgpu::RenderPipeline; 2]; 2],
    shades_layout: wgpu::BindGroupLayout,
    /// Finds how dark corners are from what is in front.
    cornering: wgpu::ComputePipeline,
    /// Finds what is in front, so that only that is lit.
    front: wgpu::RenderPipeline,
    usual: Lit,
    /// The same with the effects of [`Shaders`].
    dressed: Lit,
    nearer: wgpu::Sampler,
}

/// Draws the light of faces without holes and with them, of what is seen through, and of the sky.
struct Lit {
    faces: [wgpu::RenderPipeline; 2],
    blended: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
}

/// What a clip keeps from frame to frame: probes, shadows of what stands still, and its glass and water.
pub struct Scenery {
    probes: wgpu::Buffer,
    painting: wgpu::Buffer,
    maps: [wgpu::TextureView; 3],
    panes: Vec<[Corner; 3]>,
}

fn storage(binding: u32, stages: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    buffer(
        binding,
        stages,
        wgpu::BufferBindingType::Storage { read_only: true },
    )
}

fn buffer(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const FLAT: wgpu::VertexBufferLayout = wgpu::VertexBufferLayout {
    array_stride: 12,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
};
const NUMBERED: wgpu::VertexBufferLayout = wgpu::VertexBufferLayout {
    array_stride: 16,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32],
};

impl Painter {
    pub fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let code = concat!(include_str!("trace.wgsl"), include_str!("raster.wgsl"));
        let source = wgpu::ShaderModuleDescriptor {
            label: Some("raster"),
            source: wgpu::ShaderSource::Wgsl(code.into()),
        };
        // SAFETY: as for the shader that traces: buffers are indexed by numbers made for them here,
        // and every loop counts to a limit.
        let module = unsafe {
            device.create_shader_module_trusted(source, wgpu::ShaderRuntimeChecks::unchecked())
        };
        let [baking, packing, cornering] = ["bake", "pack", "corner"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let uniform = |binding| buffer(binding, both, wgpu::BufferBindingType::Uniform);
        let depth = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let common = [
            uniform(0),
            storage(2, both),
            storage(3, both),
            storage(4, both),
            storage(8, both),
            uniform(12),
        ];
        let mut all = common.to_vec();
        all.extend([6, 21].map(|binding| storage(binding, wgpu::ShaderStages::FRAGMENT)));
        all.push(wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::AccelerationStructure {
                vertex_return: false,
            },
            count: None,
        });
        all.extend([
            storage(5, both),
            storage(11, both),
            depth(13),
            depth(14),
            depth(15),
        ]);
        all.push(wgpu::BindGroupLayoutEntry {
            binding: 16,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            count: None,
        });
        let laid = |entries: &[_]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries,
            })
        };
        let [shades_layout, layout] = [laid(&common), laid(&all)];
        let pipeline = |way: Way| {
            let of = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(if way.shadow { &shades_layout } else { &layout })],
                immediate_size: 0,
            });
            let target = [Some(wgpu::ColorTargetState {
                format: COLOUR,
                blend: way.blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })];
            let effects = [("EFFECTS", f64::from(u8::from(way.effects)))];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(way.vertex),
                layout: Some(&of),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(way.vertex),
                    compilation_options: Default::default(),
                    buffers: way.buffers,
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(way.writes),
                    depth_compare: Some(if way.shadow {
                        wgpu::CompareFunction::Less
                    } else {
                        wgpu::CompareFunction::GreaterEqual
                    }),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: if way.shadow { 1 } else { EDGES },
                    alpha_to_coverage_enabled: way.covers,
                    ..Default::default()
                },
                fragment: way.fragment.map(|name| wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &effects,
                        ..Default::default()
                    },
                    targets: if way.shadow { &[] } else { &target },
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let flat = &[Some(FLAT)][..];
        let numbered = &[Some(NUMBERED)][..];
        let usual = Way {
            vertex: "stands",
            fragment: Some("solid"),
            buffers: flat,
            shadow: false,
            blend: false,
            writes: true,
            covers: false,
            effects: true,
        };
        let lit = |effects| {
            let usual = Way { effects, ..usual };
            Lit {
                faces: [
                    pipeline(Way {
                        writes: false,
                        ..usual
                    }),
                    pipeline(Way {
                        fragment: Some("pierced"),
                        covers: true,
                        ..usual
                    }),
                ],
                blended: pipeline(Way {
                    vertex: "floats",
                    fragment: Some("blended"),
                    buffers: numbered,
                    blend: true,
                    writes: false,
                    ..usual
                }),
                sky: pipeline(Way {
                    vertex: "everywhere",
                    fragment: Some("open_sky"),
                    buffers: &[],
                    writes: false,
                    ..usual
                }),
            }
        };
        let shades = ["shades_near", "shades_far"].map(|vertex| {
            [None, Some("cut")].map(|fragment| {
                pipeline(Way {
                    vertex,
                    fragment,
                    shadow: true,
                    ..usual
                })
            })
        });
        Self {
            front: pipeline(Way {
                fragment: None,
                ..usual
            }),
            usual: lit(false),
            dressed: lit(true),
            nearer: device.create_sampler(&wgpu::SamplerDescriptor {
                compare: Some(wgpu::CompareFunction::LessEqual),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            shades,
            shades_layout,
            layout,
            baking,
            packing,
            cornering,
        }
    }
}

/// How one kind of triangles is drawn.
#[derive(Clone, Copy)]
struct Way<'a> {
    vertex: &'a str,
    fragment: Option<&'a str>,
    buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    shadow: bool,
    blend: bool,
    writes: bool,
    covers: bool,
    effects: bool,
}

/// From the world to a map that looks along the light of the sun, in columns.
fn sunward(sun: Point, middle: Point, reach: f32) -> [[f32; 4]; 4] {
    let across = [sun[2], 0.0, -sun[0]];
    let long = dot(across, across).sqrt().max(1e-6);
    let right = across.map(|v| v / long);
    let up = cross(sun, right);
    let rows = [
        (right.map(|v| v / reach), -dot(right, middle) / reach),
        (up.map(|v| v / reach), -dot(up, middle) / reach),
        (sun.map(|v| -v / DEEP), dot(sun, middle) / DEEP + 0.5),
    ];
    let mut columns = [[0.0; 4]; 4];
    for (row, (turn, shift)) in rows.into_iter().enumerate() {
        for axis in 0..3 {
            columns[axis][row] = turn[axis];
        }
        columns[3][row] = shift;
    }
    columns[3][3] = 1.0;
    columns
}

/// Lattices of whole bricks around a place, and their bricks in the order that probes lie in.
fn laid_out(centre: [f64; 3], origin: [f64; 3]) -> ([Lattice; 2], Vec<Brick>) {
    let mut bricks = Vec::new();
    let mut lattice = 0;
    let lattices = LATTICES.map(|(step, count)| {
        let from = bricks.len() * SIZE / PROBE as usize;
        let sides = BRICK.map(|side| f64::from(side) * f64::from(step));
        let corner: [i64; 3] = std::array::from_fn(|i| {
            let half = f64::from(count[i]) * f64::from(step) / 2.0;
            ((centre[i] - half) / sides[i]).round() as i64 * sides[i] as i64
        });
        let [wide, high, deep] = std::array::from_fn(|i| i64::from(count[i] / BRICK[i]));
        for number in 0..wide * high * deep {
            let at = [number % wide, number / wide % high, number / (wide * high)];
            bricks.push(Brick {
                lattice,
                corner: std::array::from_fn(|i| corner[i] + at[i] * sides[i] as i64),
            });
        }
        lattice += 1;
        Lattice {
            first: first_probe(corner, origin),
            step,
            count,
            from: from as u32,
        }
    });
    (lattices, bricks)
}

/// Probes stand in the middle of the first block of their step, a little higher than the top of a slab.
fn first_probe(corner: [i64; 3], origin: [f64; 3]) -> Point {
    std::array::from_fn(|i| (corner[i] as f64 + [0.5, 0.53, 0.5][i] - origin[i]) as f32)
}

impl Brick {
    fn place(&self, number: usize, origin: [f64; 3]) -> Place {
        Place {
            first: first_probe(self.corner, origin),
            step: LATTICES[self.lattice].0,
            from: (number * SIZE / PROBE as usize) as u32,
            seed: self.corner.map(|c| c as u32 ^ (self.lattice as u32) << 31),
        }
    }
}

/// Glass, water and puffs of some triangles, which are mixed with what is behind them.
fn see_through<'a>(
    parts: impl IntoIterator<Item = &'a &'a Triangles>,
    mut first: u32,
) -> Vec<[Corner; 3]> {
    let mut found = Vec::new();
    for part in parts {
        for (at, surface) in part.corners.iter().zip(&part.surfaces) {
            if surface.flags & (GLASS | WATER | PUFF) != 0 {
                found.push(at.map(|at| Corner { at, surface: first }));
            }
            first += 1;
        }
    }
    found
}

impl Gpu {
    fn map(&self, name: &str) -> wgpu::TextureView {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(name),
            size: wgpu::Extent3d {
                width: MAP,
                height: MAP,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        texture.create_view(&Default::default())
    }

    /// Gathers what all frames of a clip share. `first` has only what moves in place, which takes part
    /// in the light. Light is baked only where `baked` has none.
    pub fn scenery(
        &self,
        painter: &Painter,
        still: &Still,
        terrain: &Mesh,
        view: &View,
        first: &Moment,
        (baked, setting): (&mut Baked, &Setting),
    ) -> Result<Scenery, String> {
        let middle: Point = std::array::from_fn(|i| (setting.middle[i] - view.origin[i]) as f32);
        let mut params = params(first.camera, view);
        let sun = [params.sun[0], params.sun[1], params.sun[2]];
        let (lattices, bricks) = laid_out(setting.middle, view.origin);
        let painting = Painting {
            sunward: REACH.map(|reach| sunward(sun, middle, reach)),
            texels: [
                2.0 * REACH[0] / MAP as f32,
                2.0 * REACH[1] / MAP as f32,
                DEEP,
                0.0,
            ],
            lattices,
        };
        params.bounces = BOUNCES;
        params.sun[3] = Shaders::default().soft.to_radians().cos();
        params.samples = RAYS;
        params.lamps = still.lamps.len() as u32;
        let (light, missing) = baked.find(setting, &bricks);
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let probes = self.filled("probes", usage, &[&light]);
        if !missing.is_empty() {
            let places: Vec<Place> = missing
                .iter()
                .map(|&number| bricks[number].place(number, view.origin))
                .collect();
            self.bake(painter, still, first, params, &places, &probes)?;
            self.read(self.send(&probes), |light| {
                baked.keep(setting, &bricks, &missing, light)
            })??;
        }
        let none = nothing();
        let ground = pieces(std::slice::from_ref(terrain), &none);
        let scenery = Scenery {
            probes,
            painting: self.uniform(&painting),
            maps: ["still near", "still far", "moving near"].map(|name| self.map(name)),
            panes: see_through(ground.iter().flatten(), 0),
        };
        let group = self.shades_group(
            painter,
            still,
            &scenery,
            &self.uniform(&params),
            &self.storage("none", &[]),
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for (k, map) in scenery.maps[..2].iter().enumerate() {
            let mut pass = shadow_pass(&mut encoder, map);
            pass.set_bind_group(0, &group, &[]);
            draw(
                &mut pass,
                &painter.shades[k],
                &still.drawn[0],
                still.drawn[0].counts,
                0,
            );
        }
        self.queue.submit([encoder.finish()]);
        Ok(scenery)
    }

    fn uniform(&self, value: &impl Pod) -> wgpu::Buffer {
        self.filled(
            "uniform",
            wgpu::BufferUsages::UNIFORM,
            &[bytemuck::bytes_of(value)],
        )
    }

    fn bake(
        &self,
        painter: &Painter,
        still: &Still,
        first: &Moment,
        params: Params,
        places: &[Place],
        probes: &wgpu::Buffer,
    ) -> Result<(), String> {
        let mut world = World::new(&self.device);
        world.put(&still.terrain, SHADES | SEEN);
        world.put(&still.clouds, SEEN);
        world.put(&self.lying(still, first.lying)?, SHADES | SEEN);
        let none = nothing();
        let bodies = pieces(&first.moving, &none);
        let corners = self.corners(&bodies);
        world.put(&self.build(&corners, corners.counts), SHADES | SEEN);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures([], [&world.tlas]);
        self.queue.submit([encoder.finish()]);
        let bases = self.bases(still, &world);
        let lamps = self.storage("lamps", bytemuck::cast_slice(&still.lamps));
        let surfaces: Vec<&[u8]> = bodies.iter().flatten().map(|part| as_bytes(part)).collect();
        let surfaces = self.filled("moving", wgpu::BufferUsages::STORAGE, &surfaces);
        let params = self.uniform(&params);
        let groups = BRICK.iter().product::<u32>() / 64;
        for some in places.chunks(BRICKS_AT_ONCE) {
            let mut places = [Place::zeroed(); BRICKS_AT_ONCE];
            places[..some.len()].copy_from_slice(some);
            let baking = self.uniform(&Baking {
                places,
                count: some.len() as u32,
                rays: RAYS,
                pad: [0; 2],
            });
            let bound: [(u32, wgpu::BindingResource); 10] = [
                (0, params.as_entire_binding()),
                (1, world.tlas.as_binding()),
                (2, still.surfaces.as_entire_binding()),
                (3, still.images.as_entire_binding()),
                (4, still.texels.as_entire_binding()),
                (5, lamps.as_entire_binding()),
                (6, bases.as_entire_binding()),
                (8, surfaces.as_entire_binding()),
                (9, baking.as_entire_binding()),
                (10, probes.as_entire_binding()),
            ];
            let group = self.bound(&painter.baking.get_bind_group_layout(0), bound);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&painter.baking);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(some.len() as u32 * groups, 1, 1);
            }
            self.queue.submit([encoder.finish()]);
            self.wait()?;
        }
        Ok(())
    }

    /// Numbers of the first surfaces of every part of a world, those without holes and those with them.
    pub(super) fn bases(&self, still: &Still, world: &World) -> wgpu::Buffer {
        let [clouds, lying, moving] = still.after;
        let bases: Vec<u32> = [0, clouds, lying, moving, moving]
            .into_iter()
            .zip(&world.solid)
            .flat_map(|(first, solid)| [first, first + solid])
            .collect();
        self.storage("bases", bytemuck::cast_slice(&bases))
    }

    fn bound<const N: usize>(
        &self,
        layout: &wgpu::BindGroupLayout,
        bound: [(u32, wgpu::BindingResource); N],
    ) -> wgpu::BindGroup {
        let entries = bound.map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries,
        })
    }

    fn shades_group(
        &self,
        painter: &Painter,
        still: &Still,
        scenery: &Scenery,
        params: &wgpu::Buffer,
        moving: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.bound(
            &painter.shades_layout,
            [
                (0, params.as_entire_binding()),
                (2, still.surfaces.as_entire_binding()),
                (3, still.images.as_entire_binding()),
                (4, still.texels.as_entire_binding()),
                (8, moving.as_entire_binding()),
                (12, scenery.painting.as_entire_binding()),
            ],
        )
    }

    /// Draws one moment; its light is left on the card as three halves to a pixel.
    pub fn paint(
        &self,
        painter: &Painter,
        still: &Still,
        scenery: &Scenery,
        moment: &Moment,
        view: &View,
    ) -> Result<wgpu::Buffer, String> {
        let (width, height) = (moment.camera.width, moment.camera.height);
        let none = nothing();
        let mut bodies = pieces(&moment.moving, &none);
        let shining = some(&moment.moving, |mesh| &mesh.shining);
        let dull = bodies[1].iter().map(|part| part.corners.len() as u32).sum();
        bodies[1].extend(&shining);
        let mut params = params(moment.camera, view);
        let flashes = lamps(&moment.moving);
        params.flashes = flashes.len() as u32;
        params.lamps = params.flashes;
        let surfaces: Vec<&[u8]> = bodies
            .iter()
            .flatten()
            .map(|p| super::as_bytes(p))
            .collect();
        let moving = self.filled("moving", wgpu::BufferUsages::STORAGE, &surfaces);
        let base = still.after[2];
        let corners = self.corners(&bodies);

        let mut world = World::new(&self.device);
        world.put(&still.terrain, SHADES | SEEN);
        world.put(&still.clouds, SEEN);
        world.put(&self.lying(still, moment.lying)?, SHADES | SEEN);
        world.put(&self.build(&corners, corners.counts), SEEN);
        world.put(&self.build(&corners, [corners.counts[0], dull]), SHADES);
        let bases = self.bases(still, &world);

        let mut panes = scenery.panes.clone();
        panes.extend(see_through(bodies.iter().flatten(), base));
        let eye = [params.eye[0], params.eye[1], params.eye[2]];
        panes.sort_by_cached_key(|pane| {
            let away: f32 = (0..3)
                .map(|i| ((pane[0].at[i] + pane[1].at[i] + pane[2].at[i]) / 3.0 - eye[i]).powi(2))
                .sum();
            std::cmp::Reverse(away.to_bits())
        });
        panes.push([Corner::zeroed(); 3]);
        let panes_on_card = self.filled(
            "panes",
            wgpu::BufferUsages::VERTEX,
            &[bytemuck::cast_slice(&panes)],
        );

        let uniform = self.uniform(&params);
        let flashes = self.storage("lamps", bytemuck::cast_slice(&flashes));
        let shades = self.shades_group(painter, still, scenery, &uniform, &moving);
        let deepens = params.contact > 0.0;
        let pixels = if deepens {
            u64::from(width) * u64::from(height)
        } else {
            1
        };
        let dark = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("corners"),
            size: pixels * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let map = |i: usize| wgpu::BindingResource::TextureView(&scenery.maps[i]);
        let group = self.bound(
            &painter.layout,
            [
                (0, uniform.as_entire_binding()),
                (1, world.tlas.as_binding()),
                (2, still.surfaces.as_entire_binding()),
                (3, still.images.as_entire_binding()),
                (4, still.texels.as_entire_binding()),
                (5, flashes.as_entire_binding()),
                (6, bases.as_entire_binding()),
                (8, moving.as_entire_binding()),
                (11, scenery.probes.as_entire_binding()),
                (12, scenery.painting.as_entire_binding()),
                (13, map(0)),
                (14, map(1)),
                (15, map(2)),
                (16, wgpu::BindingResource::Sampler(&painter.nearer)),
                (21, dark.as_entire_binding()),
            ],
        );
        let sized = |size: [u32; 2], format, samples, more| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | more,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let texture = |format, samples, more| sized([width, height], format, samples, more);
        let none = wgpu::TextureUsages::empty();
        let seen = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let sharp = seen(&texture(COLOUR, EDGES, none));
        // A card packs depth tighter when no shader reads it, so without need they get a pixel instead.
        let read = wgpu::TextureUsages::TEXTURE_BINDING;
        let looked = deepens || params.lens > 0.0;
        let depth = seen(&texture(DEPTH, EDGES, if looked { read } else { none }));
        let depths = if looked {
            depth.clone()
        } else {
            seen(&sized([1; 2], DEPTH, EDGES, read))
        };
        let picture = texture(COLOUR, 1, wgpu::TextureUsages::TEXTURE_BINDING);

        let lying = moment.lying.map(|n| n as u32 + 1);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures([], [&world.tlas]);
        {
            let mut pass = shadow_pass(&mut encoder, &scenery.maps[2]);
            pass.set_bind_group(0, &shades, &[]);
            draw(
                &mut pass,
                &painter.shades[0],
                &corners,
                corners.counts,
                base,
            );
            draw(
                &mut pass,
                &painter.shades[0],
                &still.lying,
                lying,
                still.after[1],
            );
        }
        let [ground, clouds] = &still.drawn;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                depth_stencil_attachment: Some(depth_of(&depth, wgpu::LoadOp::Clear(0.0))),
                ..Default::default()
            });
            pass.set_bind_group(0, &group, &[]);
            let front = [&painter.front];
            draw(&mut pass, front, ground, ground.counts, 0);
            draw(&mut pass, front, clouds, clouds.counts, still.after[0]);
            draw(&mut pass, front, &still.lying, lying, still.after[1]);
            draw(&mut pass, front, &corners, corners.counts, base);
        }
        if deepens {
            let group = self.bound(
                &painter.cornering.get_bind_group_layout(0),
                [
                    (0, uniform.as_entire_binding()),
                    (19, wgpu::BindingResource::TextureView(&depth)),
                    (20, dark.as_entire_binding()),
                ],
            );
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&painter.cornering);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        {
            let resolved = seen(&picture);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &sharp,
                    depth_slice: None,
                    resolve_target: Some(&resolved),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(depth_of(&depth, wgpu::LoadOp::Load)),
                ..Default::default()
            });
            pass.set_bind_group(0, &group, &[]);
            let lit = if view.shaders == Shaders::default() {
                &painter.usual
            } else {
                &painter.dressed
            };
            draw(&mut pass, &lit.faces, ground, ground.counts, 0);
            draw(&mut pass, &lit.faces, clouds, clouds.counts, still.after[0]);
            draw(&mut pass, &lit.faces, &still.lying, lying, still.after[1]);
            draw(&mut pass, &lit.faces, &corners, corners.counts, base);
            pass.set_pipeline(&lit.sky);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&lit.blended);
            pass.set_vertex_buffer(0, panes_on_card.slice(..));
            pass.draw(0..panes.len() as u32 * 3, 0..1);
        }
        let light = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light"),
            size: (u64::from(width) * u64::from(height) * 6).next_multiple_of(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let drawn = seen(&picture);
        let group = self.bound(
            &painter.packing.get_bind_group_layout(0),
            [
                (0, uniform.as_entire_binding()),
                (17, wgpu::BindingResource::TextureView(&drawn)),
                (18, light.as_entire_binding()),
                (19, wgpu::BindingResource::TextureView(&depths)),
            ],
        );
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&painter.packing);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                (width * height).div_ceil(2).div_ceil(64 * PACKED_ROWS),
                PACKED_ROWS,
                1,
            );
        }
        self.queue.submit([encoder.finish()]);
        Ok(light)
    }
}

/// The place that most of a shot looks at: a little ahead of the camera on its way.
pub fn middle(shot: &Shot) -> [f64; 3] {
    let last = shot.frames().saturating_sub(1) * shot.shutter.moments;
    let mut sum = [0.0; 3];
    for moment in [0, last / 2, last] {
        let camera = shot.camera_at(moment);
        let (sin, cos) = camera.yaw.to_radians().sin_cos();
        let ahead = [
            camera.x - AHEAD * sin,
            camera.y + ABOVE,
            camera.z + AHEAD * cos,
        ];
        for (sum, at) in sum.iter_mut().zip(ahead) {
            *sum += at / 3.0;
        }
    }
    sum
}

fn depth_of(
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<f32>,
) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load,
            store: wgpu::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}

fn shadow_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    map: &wgpu::TextureView,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        depth_stencil_attachment: Some(depth_of(map, wgpu::LoadOp::Clear(1.0))),
        ..Default::default()
    })
}

/// Draws the first `counts` triangles without holes and with them, whose surfaces start at `base`.
fn draw<'a>(
    pass: &mut wgpu::RenderPass,
    ways: impl IntoIterator<Item = &'a wgpu::RenderPipeline>,
    corners: &Corners,
    counts: [u32; 2],
    base: u32,
) {
    let mut first = base;
    for (i, way) in ways.into_iter().enumerate() {
        pass.set_pipeline(way);
        pass.set_vertex_buffer(0, corners.buffers[i].slice(..));
        pass.draw(0..counts[i] * 3, first..first + 1);
        first += corners.counts[i];
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::assets::{TexImage, Texel};
    use crate::effects::Lying;
    use crate::gpu::{Pixel, Quality};
    use crate::mesh::Finish;
    use crate::renderer::Camera;
    use crate::shot::Light;
    use crate::weather::Weather;

    const SIDE: u32 = 128;

    fn grey() -> TexImage {
        let pix = vec![Texel {
            r: 160,
            g: 150,
            b: 140,
            a: 255,
        }];
        TexImage {
            w: 1,
            h: 1,
            pix,
            has_transparent: false,
            has_translucent: false,
            mips: Default::default(),
        }
    }

    /// A wide floor with a box on it.
    fn yard(image: &TexImage) -> Mesh {
        let mut mesh = Mesh::default();
        let mut face = |corners: [Point; 4], normal: Point| {
            mesh.polygon(
                &corners,
                &[[0.5; 2]; 4],
                normal,
                (0, image),
                Finish::default(),
            );
        };
        let floor = |x: f32, z: f32| [x * 40.0, 0.0, z * 40.0];
        face(
            [
                floor(-1., -1.),
                floor(1., -1.),
                floor(1., 1.),
                floor(-1., 1.),
            ],
            [0., 1., 0.],
        );
        for axis in 0..3 {
            for sign in [-1.0, 1.0] {
                let corner = |a: f32, b: f32| {
                    let mut at = [0.0, 2.0, 0.0];
                    at[axis] += 2.0 * sign;
                    at[(axis + 1) % 3] += 2.0 * a;
                    at[(axis + 2) % 3] += 2.0 * b;
                    at
                };
                let mut normal = [0.0; 3];
                normal[axis] = sign;
                face(
                    [
                        corner(-1., -1.),
                        corner(1., -1.),
                        corner(1., 1.),
                        corner(-1., 1.),
                    ],
                    normal,
                );
            }
        }
        mesh
    }

    /// Mean light of a square of 16 by 16 pixels.
    fn patch(light: &[[f32; 3]], [x, y]: [usize; 2]) -> f32 {
        let of = |i: usize| light[(y + i / 16) * SIDE as usize + x + i % 16];
        (0..256).map(|i| of(i).iter().sum::<f32>()).sum::<f32>() / 768.0
    }

    #[test]
    fn a_picture_without_rays_is_as_bright_as_one_with_them() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        let image = grey();
        let terrain = yard(&image);
        let still = gpu.keep(
            &terrain,
            &Mesh::default(),
            &Lying::default(),
            &[Arc::new(image)],
        );
        let camera: Camera = serde_json::from_str(
            r#"{"x":0,"y":14,"z":-16,"yaw":0,"pitch":40,"fov":60,"width":128,"height":128}"#,
        )
        .unwrap();
        let moment = Moment {
            camera,
            moving: Vec::new(),
            lying: [0; 2],
        };
        let light = Light {
            sun: [90.0, 40.0],
            haze: 0.0,
            exposure: 0.0,
        };
        let view = View {
            origin: [0.0; 3],
            light,
            weather: Weather::default(),
            second: 0.0,
            flash: 0.0,
            shaders: Default::default(),
            focus: None,
            frame: 0,
        };
        let painter = Painter::new(&gpu);
        let mut baked = Baked::default();
        let setting = Setting::without(Vec::new());
        let mut scenery = || {
            let light = (&mut baked, &setting);
            gpu.scenery(&painter, &still, &terrain, &view, &moment, light)
                .unwrap()
        };
        scenery();
        let scenery = scenery();
        let painted = gpu
            .paint(&painter, &still, &scenery, &moment, &view)
            .unwrap();
        let painted: Vec<u16> = gpu.receive(gpu.send(&painted)).unwrap();
        let painted: Vec<_> = painted
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| [c[0], c[1], c[2]].map(whole))
            .collect();
        let quality = Quality {
            samples: 64,
            bounces: 2,
            looks: 0,
        };
        let raised = gpu.raise(&still, &[moment], view, quality).unwrap();
        let traced: Vec<Pixel> = gpu.receive(gpu.trace(raised, false).unwrap()).unwrap();
        let traced: Vec<_> = traced
            .iter()
            .map(|p| [0, 1, 2].map(|i| p.exact[i] / p.exact[3]))
            .collect();
        let places = [[8, 100], [104, 100], [56, 56], [90, 62], [28, 62]];
        let lights = places.map(|at| [patch(&painted, at), patch(&traced, at)]);
        for [painted, traced] in lights {
            assert!((painted / traced - 1.0).abs() < 0.15, "{lights:?}");
        }
        let darkest = lights.iter().map(|[_, t]| *t).fold(f32::MAX, f32::min);
        assert!(
            darkest * 2.0 < lights[0][1],
            "no shadow is looked at: {lights:?}"
        );
    }

    fn whole(half: u16) -> f32 {
        let (power, part) = (i32::from(half >> 10 & 31), f32::from(half & 1023));
        (1.0 + part / 1024.0) * 2f32.powi(power - 15)
    }
}
