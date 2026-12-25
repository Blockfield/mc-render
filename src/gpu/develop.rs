//! Turns the light of a frame into a picture: filter, glow around bright places, tone and colour.
use rayon::prelude::*;

use super::Pixel;

pub type Rgb = [f32; 3];

const KERNEL: [f32; 3] = [0.375, 0.25, 0.0625];
/// Passes of the filter; each doubles its reach.
const PASSES: usize = 5;
/// From this many samples on, the filter leaves the picture alone.
const CLEAN_SAMPLES: f32 = 512.0;
const GLOW_SHARE: f32 = 0.06;
pub(super) const EXPOSURE: f32 = 0.55;
/// Radii of the glow, in blocks of 4 pixels of a picture 1080 pixels high.
pub(super) const GLOW_RADII: [usize; 3] = [2, 6, 18];
const SATURATION: f32 = 1.28;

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

/// 8-bit RGB rows of a frame `width` pixels wide; `stops` brightens or darkens it.
pub fn develop(mut light: Vec<Rgb>, width: usize, stops: f32) -> Vec<u8> {
    add_glow(&mut light, width);
    let exposure = EXPOSURE * stops.exp2();
    light
        .par_iter()
        .flat_map_iter(|c| tone(c.map(|v| v * exposure)))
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
fn add_glow(light: &mut [Rgb], width: usize) {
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
            c[i] += (around - c[i]) * GLOW_SHARE;
        }
    });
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

/// Hable's filmic curve for each channel, then a little more colour.
fn tone(c: Rgb) -> [u8; 3] {
    let curve =
        |x: f32| ((x * (0.22 * x + 0.03) + 0.002) / (x * (0.22 * x + 0.3) + 0.06)) - 0.002 / 0.06;
    let white = curve(11.2);
    let c = c.map(|v| curve(v.max(0.0) * 2.0) / white);
    let grey = luma(c);
    c.map(|v| {
        let v = (grey + (v - grey) * SATURATION).clamp(0.0, 1.0);
        (v.powf(1.0 / 2.2) * 255.0 + 0.5) as u8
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
        let shades: Vec<u8> = (0..200).map(|i| tone([i as f32 * 0.1; 3])[0]).collect();
        assert!(shades.is_sorted());
        assert_eq!((shades[0], shades[199]), (0, 255));
    }
}
