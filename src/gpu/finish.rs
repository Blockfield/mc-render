//! `develop` on the card itself, and frames ready for a video encoder.
use bytemuck::{Pod, Zeroable};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use super::develop::{GLOW_RADII, Grade, glow_reach, streak_reach};
use super::{Gpu, Traced};

/// Side of a workgroup of the shader.
const GROUP: u32 = 8;
/// Box blurs along both axes that make one glow.
const BLURS: usize = 3;
/// Bytes of a colour in the buffers of the shader.
const COLOUR: u64 = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Params {
    size: [u32; 2],
    small: [u32; 2],
    out: [u32; 2],
    pad: [u32; 2],
    grade: Grade,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Blur {
    small: [u32; 2],
    along: [u32; 2],
    radius: u32,
    pad: u32,
}

/// One step of the work: a shader, what it reads and writes, and how many groups it takes.
struct Step {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    groups: [u32; 2],
    /// Only a picture with streaks needs it.
    flares: bool,
}

/// The light of a frame as halves, three to a pixel.
pub enum Light<'a> {
    Halves(&'a [[u16; 3]]),
    /// Already on the card, in a buffer that ends on a whole pair of halves.
    Placed(&'a wgpu::Buffer),
}

/// Turns the light of frames of one size into the planes of a video.
pub struct Finisher {
    params: Params,
    uniform: wgpu::Buffer,
    light: wgpu::Buffer,
    #[cfg(test)]
    toned: wgpu::Buffer,
    planes: wgpu::Buffer,
    steps: Vec<Step>,
}

impl Finisher {
    /// `size` is that of the frames and `out` that of the video.
    pub fn new(gpu: &Gpu, size: [u32; 2], out: [u32; 2]) -> Result<Self, String> {
        if !out[0].is_multiple_of(4) || !out[1].is_multiple_of(2) {
            return Err(format!(
                "a video cannot be {}x{}: it needs a multiple of 4 by a multiple of 2",
                out[0], out[1]
            ));
        }
        let device = &gpu.device;
        let small = size.map(|side| side.div_ceil(4));
        let area = |[w, h]: [u32; 2]| u64::from(w) * u64::from(h);
        let storage = |size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let params = Params {
            size,
            small,
            out,
            pad: [0; 2],
            grade: Grade::zeroed(),
        };
        let uniform = |bytes: &[u8]| {
            device.create_buffer_init(&BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("finish"),
            source: wgpu::ShaderSource::Wgsl(include_str!("finish.wgsl").into()),
        });
        let step = |entry: &str, bound: &[&wgpu::Buffer], groups: [u32; 2]| {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let entries: Vec<_> = (0..)
                .zip(bound)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            Step {
                pipeline,
                group,
                groups: groups.map(|side| side.div_ceil(GROUP)),
                flares: entry == "streak",
            }
        };

        let shared = uniform(bytemuck::bytes_of(&params));
        // Halves come in pairs, and a buffer ends on a whole one.
        let light = storage((area(size) * 6).next_multiple_of(4));
        let [shrunk, between] = [(); 2].map(|()| storage(area(small) * COLOUR));
        let glows = GLOW_RADII.map(|_| storage(area(small) * COLOUR));
        let [toned, wide] = [size, [out[0], size[1]]].map(|sides| storage(area(sides) * COLOUR));
        let planes = storage(area(out) * 3 / 2);
        let mut steps = vec![step("shrink", &[&shared, &light, &shrunk], small)];
        let streaks = storage(area(small) * COLOUR);
        let streak = uniform(bytemuck::bytes_of(&Blur {
            small,
            along: [1, 0],
            radius: streak_reach(small[0] as usize) as u32,
            pad: 0,
        }));
        steps.push(step("streak", &[&streak, &shrunk, &streaks], small));
        let adapted = storage(4);
        steps.push(step("meter", &[&shared, &shrunk, &adapted], [1; 2]));
        let mut sharp = &shrunk;
        for (radius, glow) in GLOW_RADII.into_iter().zip(&glows) {
            let radius = glow_reach(radius, size[1] as usize) as u32;
            let [across, down] = [[1, 0], [0, 1]].map(|along| {
                uniform(bytemuck::bytes_of(&Blur {
                    small,
                    along,
                    radius,
                    pad: 0,
                }))
            });
            for _ in 0..BLURS {
                steps.push(step("smear", &[&across, sharp, &between], small));
                steps.push(step("smear", &[&down, &between, glow], small));
                sharp = glow;
            }
        }
        let [near, mid, far] = &glows;
        steps.push(step(
            "tone",
            &[&shared, &light, near, mid, far, &toned, &streaks, &adapted],
            size,
        ));
        steps.push(step("widen", &[&shared, &toned, &wide], [out[0], size[1]]));
        for (entry, rows) in [("bright", out[1]), ("colour", out[1] / 2)] {
            steps.push(step(entry, &[&shared, &wide, &planes], [out[0] / 4, rows]));
        }
        Ok(Self {
            params,
            uniform: shared,
            light,
            #[cfg(test)]
            toned,
            planes,
            steps,
        })
    }

    /// The planes of a frame of NV12 on their way from the card, see [`Gpu::read`].
    pub fn finish(&mut self, gpu: &Gpu, light: Light, grade: Grade) -> Traced {
        self.work(gpu, light, grade);
        gpu.send(&self.planes)
    }

    fn work(&mut self, gpu: &Gpu, light: Light, grade: Grade) {
        self.params.grade = grade;
        gpu.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        match light {
            Light::Halves(light) => self.upload(gpu, bytemuck::cast_slice(light)),
            Light::Placed(light) => {
                encoder.copy_buffer_to_buffer(light, 0, &self.light, 0, self.light.size());
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in self.steps.iter().filter(|s| !s.flares || grade.flares()) {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.group, &[]);
                pass.dispatch_workgroups(step.groups[0], step.groups[1], 1);
            }
        }
        gpu.queue.submit([encoder.finish()]);
    }

    fn upload(&self, gpu: &Gpu, light: &[u8]) {
        let whole = light.len() / 4 * 4;
        gpu.queue.write_buffer(&self.light, 0, &light[..whole]);
        if let Some(&[a, b]) = light[whole..].first_chunk() {
            gpu.queue
                .write_buffer(&self.light, whole as u64, &[a, b, 0, 0]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::develop::develop;
    use crate::shot::{Filters, Shaders};

    /// 16-bit floats for the light of a test, all of them exact.
    fn half(value: u8) -> (u16, f32) {
        let power = u16::from(value % 11);
        let bits = ((power + 9) << 10) | (u16::from(value) << 2);
        let mantissa = 1.0 + f32::from(u16::from(value) << 2) / 1024.0;
        (bits, mantissa * (f32::from(power) - 6.0).exp2())
    }

    fn noise(width: usize, height: usize) -> (Vec<[u16; 3]>, Vec<[f32; 3]>) {
        (0..width * height)
            .map(|at| {
                let block = at % width / 9 + at / width / 7 * 31;
                let c = [0, 1, 2].map(|i| half(((block * 7919 + i * 104_729) >> 3) as u8));
                (c.map(|(bits, _)| bits), c.map(|(_, value)| value))
            })
            .unzip()
    }

    #[test]
    fn the_card_develops_like_the_processor() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        let (width, height) = (333, 187);
        let (halves, floats) = noise(width, height);
        let out = [width as u32 + 3, height as u32 + 1];
        let mut finisher = Finisher::new(&gpu, [width as u32, height as u32], out).unwrap();
        let strong = Filters::from([0.2, 0.5, 0.8, 0.3, 1.0, 2.0, 0.4, 1.0]);
        for (filters, flare) in [(Filters::default(), 0.0), (strong, 1.0)] {
            let shaders = Shaders {
                flare,
                adapt: flare,
                ..Shaders::default()
            };
            let grade = Grade::new(&filters, &shaders, 0.28, 3);
            finisher.work(&gpu, Light::Halves(&halves), grade);
            let toned: Vec<[f32; 4]> = gpu.receive(gpu.send(&finisher.toned)).unwrap();
            let expected = develop(floats.clone(), width, &grade);
            let got = toned
                .iter()
                .flat_map(|c| [c[0], c[1], c[2]])
                .map(|v| (v * 255.0 + 0.5) as u8);
            let worst = got.zip(&expected).map(|(a, b)| a.abs_diff(*b)).max();
            assert!(worst <= Some(1), "{filters:?} {worst:?}");
        }
    }

    #[test]
    fn a_grey_frame_has_no_colour_and_keeps_its_brightness_in_another_size() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        let (bits, value) = half(6);
        let grade = Grade::new(&Filters::default(), &Shaders::default(), 0.0, 0);
        let mut finisher = Finisher::new(&gpu, [64, 36], [96, 54]).unwrap();
        let planes = finisher.finish(&gpu, Light::Halves(&vec![[bits; 3]; 64 * 36]), grade);
        let planes: Vec<u8> = gpu.receive(planes).unwrap();
        let shade = develop(vec![[value; 3]; 16], 4, &grade)[0];
        let luma = (16.0 + 219.0 * f32::from(shade) / 255.0).round() as u8;
        assert_eq!(planes.len(), 96 * 54 * 3 / 2);
        assert!(planes[..96 * 54].iter().all(|y| y.abs_diff(luma) <= 1));
        assert!(planes[96 * 54..].iter().all(|c| *c == 128));
    }
}
