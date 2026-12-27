//! Turns the light of a frame into a picture: filter, glow around bright places, tone and colour.
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use super::Pixel;
use crate::shot::{Filters, Shaders, Shot};

pub type Rgb = [f32; 3];

const KERNEL: [f32; 3] = [0.375, 0.25, 0.0625];
/// Passes of the filter; each doubles its reach.
const PASSES: usize = 5;
/// From this many samples on, the filter leaves the picture alone.
const CLEAN_SAMPLES: f32 = 512.0;
const EXPOSURE: f32 = 0.55;
const SATURATION: f32 = 1.28;
const GLOW_SHARE: f32 = 0.06;
const GRAIN: f32 = 0.04;
const FLARE: f32 = 0.05;
const ADAPTS: f32 = 0.6;
/// The mean light of a picture that needs no other exposure, and how many stops off it goes at most.
const USUAL_LIGHT: f32 = 0.35;
const ADAPTS_MOST: f32 = 1.3;
/// Places across and down a picture that are metered.
const METERED: [usize; 2] = [32, 18];
/// Light from which on a place draws a streak.
const DAZZLES: f32 = 6.0;
/// How far a streak goes, as a share of the width of the picture, and the colour it has.
const STREAK: f32 = 0.16;
const STREAK_TINT: Rgb = [0.35, 0.6, 1.0];
/// Radii of the glow, in blocks of 4 pixels of a picture 1080 pixels high.
pub(super) const GLOW_RADII: [usize; 3] = [2, 6, 18];
/// Brightness from which the tint of lights has taken over from that of shadows.
const LIGHTS: f32 = 0.7;

/// How light becomes colour on the picture. The shader reads it as it lies here.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Grade {
    /// Tint of dark places, and how colourful the picture is.
    shadows: Rgb,
    saturation: f32,
    lights: Rgb,
    /// How much darker shadows and lighter lights are, 0 to 1.
    contrast: f32,
    /// How much bright places spill over their neighbours.
    glow: f32,
    exposure: f32,
    /// How much darker the corners are.
    corners: f32,
    /// How strong the grain is.
    grain: f32,
    /// How bright the streaks through very bright places are.
    flare: f32,
    /// Stops of exposure that a picture twice as dark gets.
    adapt: f32,
    /// Makes the grain of every frame another one.
    frame: u32,
    pad: u32,
}

impl Grade {
    pub fn new(filters: &Filters, shaders: &Shaders, stops: f32, frame: u32) -> Self {
        let Filters { warmth, split, .. } = *filters;
        let tint = |[r, g, b]: Rgb, by: f32| [r, g, b].map(|v| 1.0 + v * by);
        let warm = tint([0.12, 0.0, -0.18], warmth);
        let toned = |side: Rgb| std::array::from_fn(|i| side[i] * warm[i]);
        Self {
            shadows: toned(tint([-0.30, -0.02, 0.20], split)),
            saturation: SATURATION * filters.saturation,
            lights: toned(tint([0.12, 0.0, -0.20], split)),
            contrast: filters.contrast,
            glow: (GLOW_SHARE * filters.glow).min(1.0),
            exposure: EXPOSURE * (stops + filters.exposure).exp2(),
            corners: filters.corners,
            grain: GRAIN * filters.grain,
            flare: FLARE * shaders.flare,
            adapt: ADAPTS * shaders.adapt,
            frame,
            pad: 0,
        }
    }

    pub(super) fn flares(&self) -> bool {
        self.flare > 0.0
    }

    pub fn of(shot: &Shot, frame: usize) -> Self {
        let filters = shot.filters_at(shot.second_at(frame * shot.shutter.moments));
        let stops = shot.light.exposure;
        Self::new(&filters, &shot.shaders, stops, frame as u32)
    }
}

/// One pixel as the filter compares it with its neighbours.
#[derive(Clone, Copy)]
struct Guide {
    normal: Rgb,
    distance: f32,
    met: bool,
}

fn luma([r, g, b]: Rgb) -> f32 {
    r * 0.2126 + g * 0.7152 + b * 0.0722
}

fn scaled(v: [f32; 4], by: f32) -> Rgb {
    [v[0] * by, v[1] * by, v[2] * by]
}

/// 8-bit RGB rows of a frame `width` pixels wide.
pub fn develop(mut light: Vec<Rgb>, width: usize, grade: &Grade) -> Vec<u8> {
    let own = add_glow(&mut light, width, grade);
    let grade = &Grade {
        exposure: grade.exposure * own,
        ..*grade
    };
    let height = light.len() / width;
    light
        .par_iter()
        .enumerate()
        .flat_map_iter(|(at, c)| tone(*c, [at % width, at / width], [width, height], grade))
        .collect()
}

/// An edge-stopping à-trous blur of the scattered light alone, so that textures stay sharp.
pub fn filtered(pixels: &[Pixel], width: usize) -> Vec<Rgb> {
    let whole: f32 = pixels.par_iter().map(|p| p.exact[3]).sum();
    let samples = whole / pixels.len() as f32;
    if samples >= CLEAN_SAMPLES {
        return pixels
            .par_iter()
            .map(|p| scaled(p.exact, 1.0 / p.exact[3]))
            .collect();
    }
    let guides: Vec<Guide> = pixels
        .iter()
        .map(|p| {
            let length = p.normal[..3].iter().map(|v| v * v).sum::<f32>().sqrt();
            Guide {
                normal: scaled(p.normal, 1.0 / length.max(1e-6)),
                distance: p.lit[3] / p.exact[3],
                met: p.albedo[3] > 0.0,
            }
        })
        .collect();
    let mut light: Vec<Rgb> = pixels
        .iter()
        .map(|p| scaled(p.lit, 1.0 / p.exact[3]))
        .collect();
    let height = pixels.len() / width;
    let spread = 3.0 / samples.sqrt();
    for pass in 0..PASSES {
        let step = 1isize << pass;
        let strict = spread / (1 << pass) as f32;
        light = (0..pixels.len())
            .into_par_iter()
            .map(|at| {
                let (guide, own) = (guides[at], light[at]);
                if !guide.met {
                    return own;
                }
                let (x, y) = ((at % width) as isize, (at / width) as isize);
                let bright = luma(own);
                let mut sum = [0.0; 3];
                let mut total = 0.0;
                for dy in -2..=2isize {
                    for dx in -2..=2isize {
                        let (nx, ny) = (x + dx * step, y + dy * step);
                        if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                            continue;
                        }
                        let near = ny as usize * width + nx as usize;
                        let other = guides[near];
                        if !other.met {
                            continue;
                        }
                        let turn: f32 = (0..3).map(|i| guide.normal[i] * other.normal[i]).sum();
                        let apart = (guide.distance - other.distance).abs()
                            / (0.02 * guide.distance * step as f32 + 0.05);
                        let differs =
                            (bright - luma(light[near])).abs() / ((bright + 0.2) * strict + 1e-4);
                        let weight = KERNEL[dx.unsigned_abs()]
                            * KERNEL[dy.unsigned_abs()]
                            * turn.max(0.0).powi(48)
                            * (-apart - differs).exp();
                        total += weight;
                        for (s, v) in sum.iter_mut().zip(light[near]) {
                            *s += v * weight;
                        }
                    }
                }
                if total > 1e-6 {
                    sum.map(|v| v / total)
                } else {
                    own
                }
            })
            .collect();
    }
    pixels
        .iter()
        .zip(light)
        .map(|(p, lit)| std::array::from_fn(|i| (p.plain[i] + lit[i] * p.albedo[i]) / p.exact[3]))
        .collect()
}

/// One of [`GLOW_RADII`] in a picture of another height.
pub(super) fn glow_reach(radius: usize, height: usize) -> usize {
    radius * height.max(270) / 1080 + 1
}

/// Bright places spill over their neighbours, as in a lens.
/// Returns how much brighter the exposure has to be for this picture.
fn add_glow(light: &mut [Rgb], width: usize, grade: &Grade) -> f32 {
    let height = light.len() / width;
    let (w, h) = (width.div_ceil(4), height.div_ceil(4));
    let mut small: Vec<Rgb> = (0..w * h)
        .into_par_iter()
        .map(|at| {
            let (x0, y0) = (at % w * 4, at / w * 4);
            let mut sum = [0.0; 3];
            let mut count = 0.0;
            for y in y0..(y0 + 4).min(height) {
                for x in x0..(x0 + 4).min(width) {
                    for (s, v) in sum.iter_mut().zip(light[y * width + x]) {
                        *s += v.min(40.0);
                    }
                    count += 1.0;
                }
            }
            sum.map(|v| v / count)
        })
        .collect();
    let exposure = adapted(&small, w, h, grade.adapt);
    let streaks = if grade.flares() {
        streaked(&small, w)
    } else {
        Vec::new()
    };
    let mut spill = vec![[0.0; 3]; w * h];
    for radius in GLOW_RADII {
        small = blurred(&small, w, h, glow_reach(radius, height));
        for (s, v) in spill.iter_mut().zip(&small) {
            for (s, v) in s.iter_mut().zip(v) {
                *s += v / 3.0;
            }
        }
    }
    light.par_iter_mut().enumerate().for_each(|(at, c)| {
        let place = |v: usize, max: usize| {
            let v = ((v as f32 - 1.5) / 4.0).clamp(0.0, (max - 1) as f32);
            (v as usize, (v as usize + 1).min(max - 1), v.fract())
        };
        let (x0, x1, fx) = place(at % width, w);
        let (y0, y1, fy) = place(at / width, h);
        for i in 0..3 {
            let row = |y: usize| spill[y * w + x0][i] * (1.0 - fx) + spill[y * w + x1][i] * fx;
            let around = row(y0) * (1.0 - fy) + row(y1) * fy;
            c[i] += (around - c[i]) * grade.glow;
            if grade.flares() {
                let row =
                    |y: usize| streaks[y * w + x0][i] * (1.0 - fx) + streaks[y * w + x1][i] * fx;
                c[i] += (row(y0) * (1.0 - fy) + row(y1) * fy) * grade.flare;
            }
        }
    });
    exposure
}

/// How much brighter a picture gets for an eye that looks at it.
fn adapted(small: &[Rgb], w: usize, h: usize, adapt: f32) -> f32 {
    let [across, down] = METERED;
    let stops: f32 = (0..across * down)
        .map(|i| {
            let (x, y) = (i % across, i / across);
            let at = (2 * y + 1) * h / (2 * down) * w + (2 * x + 1) * w / (2 * across);
            luma(small[at]).clamp(0.01, 4.0).log2()
        })
        .sum();
    let off = USUAL_LIGHT.log2() - stops / (across * down) as f32;
    (off * adapt).clamp(-ADAPTS_MOST, ADAPTS_MOST).exp2()
}

/// How far streaks go in a picture `w` blocks wide.
pub(super) fn streak_reach(w: usize) -> usize {
    ((w as f32 * STREAK) as usize).max(1)
}

/// Level streaks through what dazzles.
fn streaked(small: &[Rgb], w: usize) -> Vec<Rgb> {
    let reach = streak_reach(w) as isize;
    (0..small.len())
        .into_par_iter()
        .map(|at| {
            let (x, row) = ((at % w) as isize, at - at % w);
            let mut sum = 0.0;
            for i in -reach..=reach {
                if (0..w as isize).contains(&(x + i)) {
                    let fade = 1.0 - i.unsigned_abs() as f32 / (reach + 1) as f32;
                    sum += (luma(small[row + (x + i) as usize]) - DAZZLES).max(0.0) * fade.powi(3);
                }
            }
            STREAK_TINT.map(|v| v * sum)
        })
        .collect()
}

/// Three box blurs along both axes, close to a gaussian.
fn blurred(from: &[Rgb], w: usize, h: usize, radius: usize) -> Vec<Rgb> {
    let mut now = from.to_vec();
    for _ in 0..3 {
        for (across, along, stride, step) in [(h, w, w, 1), (w, h, 1, w)] {
            let rows: Vec<Vec<Rgb>> = (0..across)
                .into_par_iter()
                .map(|row| {
                    let at = |i: usize| now[row * stride + i.min(along - 1) * step];
                    let mut sum = [0.0; 3];
                    for i in 0..=2 * radius {
                        let v = at(i.saturating_sub(radius));
                        sum = std::array::from_fn(|k| sum[k] + v[k]);
                    }
                    (0..along)
                        .map(|i| {
                            let mean = sum.map(|v| v / (2 * radius + 1) as f32);
                            let (new, old) = (at(i + radius + 1), at(i.saturating_sub(radius)));
                            sum = std::array::from_fn(|k| sum[k] + new[k] - old[k]);
                            mean
                        })
                        .collect()
                })
                .collect();
            for (row, values) in rows.into_iter().enumerate() {
                for (i, v) in values.into_iter().enumerate() {
                    now[row * stride + i * step] = v;
                }
            }
        }
    }
    now
}

/// An even number from 0 to 1 for a pixel of a frame.
fn lot(x: usize, y: usize, frame: u32) -> f32 {
    let mut v = (x as u32)
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add((y as u32).wrapping_mul(0x85EB_CA77))
        .wrapping_add(frame.wrapping_mul(0xC2B2_AE3D));
    v = (v ^ (v >> 15)).wrapping_mul(0x2C1B_3C6D);
    v = (v ^ (v >> 12)).wrapping_mul(0x297A_2D39);
    v ^= v >> 15;
    (v >> 8) as f32 / 16_777_216.0
}

/// Hable's filmic curve for each channel, then the colours of the grade.
fn tone(c: Rgb, [x, y]: [usize; 2], size: [usize; 2], grade: &Grade) -> [u8; 3] {
    let curve =
        |x: f32| ((x * (0.22 * x + 0.03) + 0.002) / (x * (0.22 * x + 0.3) + 0.06)) - 0.002 / 0.06;
    let white = curve(11.2);
    let off = |v: usize, side: usize| (v as f32 + 0.5) / side as f32 - 0.5;
    let away = 2.0 * (off(x, size[0]).powi(2) + off(y, size[1]).powi(2));
    let exposure = grade.exposure * (1.0 - grade.corners * away.powf(1.5));
    let c = c.map(|v| curve((v * exposure).max(0.0) * 2.0) / white);
    let grey = luma(c);
    let share = (grey.max(0.0).sqrt() / LIGHTS).min(1.0);
    let grain = (lot(x, y, grade.frame) + lot(x + 7919, y, grade.frame) - 1.0) * grade.grain;
    std::array::from_fn(|i| {
        let v = (grey + (c[i] - grey) * grade.saturation).clamp(0.0, 1.0);
        let tint = grade.shadows[i] + (grade.lights[i] - grade.shadows[i]) * share;
        let v = (v * tint).min(1.0).powf(1.0 / 2.2);
        let deep = v * v * (3.0 - 2.0 * v);
        let v = v + (deep - v) * grade.contrast;
        let v = v + grain * (1.0 - v);
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(lit: f32, normal: Rgb) -> Pixel {
        Pixel {
            lit: [lit, lit, lit, 5.0],
            plain: [0.0; 4],
            albedo: [1.0; 4],
            normal: [normal[0], normal[1], normal[2], 1.0],
            exact: [lit, lit, lit, 1.0],
        }
    }

    #[test]
    fn the_filter_evens_a_wall_but_not_across_its_edge() {
        let width = 32;
        let pixels: Vec<Pixel> = (0..width * 16)
            .map(|at| {
                let noise = if (at * 7919) % 5 < 2 { 0.3 } else { -0.2 };
                if at % width < 16 {
                    pixel(1.0 + noise, [1.0, 0.0, 0.0])
                } else {
                    pixel(4.0 + noise, [0.0, 1.0, 0.0])
                }
            })
            .collect();
        let out = filtered(&pixels, width);
        let middle = &out[8 * width..9 * width];
        assert!(
            middle[..16].iter().all(|c| (c[0] - 1.0).abs() < 0.15),
            "{middle:?}"
        );
        assert!(
            middle[16..].iter().all(|c| (c[0] - 4.0).abs() < 0.15),
            "{middle:?}"
        );
    }

    #[test]
    fn a_blur_keeps_the_amount_of_light() {
        let mut dot = vec![[0.0; 3]; 41 * 41];
        dot[20 * 41 + 20] = [1.0; 3];
        let sum: f32 = blurred(&dot, 41, 41, 3).iter().map(|c| c[0]).sum();
        assert!((sum - 1.0).abs() < 1e-3, "{sum}");
    }

    #[test]
    fn brighter_light_is_never_darker_on_the_picture() {
        let strong = Filters::from([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
        for filters in [Filters::default(), strong] {
            let grade = Grade {
                exposure: 1.0,
                ..Grade::new(&filters, &Shaders::default(), 0.0, 0)
            };
            let shade = |i| tone([i as f32 * 0.1; 3], [8, 8], [16, 16], &grade)[1];
            let shades: Vec<u8> = (0..200).map(shade).collect();
            assert!(shades.is_sorted(), "{shades:?}");
            assert_eq!((shades[0], shades[199]), (0, 255));
        }
    }
}
