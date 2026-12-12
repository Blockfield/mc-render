//! Keep the lossless master until the delivery format is known.
use webp::{Encoder, WebPConfig};

pub fn encode(input: &[u8], quality: u8) -> Result<Vec<u8>, String> {
    let mut decoder = png::Decoder::new(input);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let (w, h) = reader.info().size();
    if w > 4096 || h > 4096 || w == 0 || h == 0 || w * h > 10_000_000 {
        return Err("invalid frame size".into());
    }
    let mut pixels = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut pixels).map_err(|e| e.to_string())?;
    match info.color_type {
        png::ColorType::Rgb => encode_pixels(Encoder::from_rgb(&pixels, w, h), quality),
        png::ColorType::Rgba => encode_pixels(Encoder::from_rgba(&pixels, w, h), quality),
        _ => Err("expected RGB or RGBA".into()),
    }
}

/// Encodes RGB8 rows straight from the renderer, without a PNG round trip.
pub fn encode_rgb(rgb: &[u8], w: u32, h: u32, quality: u8) -> Result<Vec<u8>, String> {
    if w == 0 || h == 0 || rgb.len() != w as usize * h as usize * 3 {
        return Err("invalid frame size".into());
    }
    encode_pixels(Encoder::from_rgb(rgb, w, h), quality)
}

fn encode_pixels(encoder: Encoder<'_>, quality: u8) -> Result<Vec<u8>, String> {
    let mut config = WebPConfig::new().map_err(|_| "WebP initialization failed")?;
    config.quality = f32::from(quality);
    config.method = 0;
    config.thread_level = 0;
    encoder
        .encode_advanced(&config)
        .map(|bytes| bytes.to_vec())
        .map_err(|e| format!("WebP: {e:?}"))
}

/// Area-averaged RGB8 downscale to `dw` wide, keeping the aspect ratio.
pub fn downscale_rgb(rgb: &[u8], w: u32, h: u32, dw: u32) -> (Vec<u8>, u32, u32) {
    if dw == 0 || dw >= w {
        return (rgb.to_vec(), w, h);
    }
    let (w, h) = (w as usize, h as usize);
    let dw = dw as usize;
    let dh = ((h * dw + w / 2) / w).max(1);
    // Source span [lo, hi) of destination cell i, in whole pixels; spans cover every source pixel once.
    let span = |i: usize, d: usize, s: usize| (i * s / d, ((i + 1) * s / d).max(i * s / d + 1));
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let (y0, y1) = span(y, dh, h);
        for x in 0..dw {
            let (x0, x1) = span(x, dw, w);
            let mut sum = [0u32; 3];
            for sy in y0..y1 {
                for px in rgb[(sy * w + x0) * 3..(sy * w + x1) * 3].as_chunks::<3>().0 {
                    sum[0] += u32::from(px[0]);
                    sum[1] += u32::from(px[1]);
                    sum[2] += u32::from(px[2]);
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            let o = (y * dw + x) * 3;
            for k in 0..3 {
                out[o + k] = ((sum[k] + n / 2) / n) as u8;
            }
        }
    }
    (out, dw as u32, dh as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downscale_averages_whole_cells() {
        // 4x2 → 2x1: each output pixel averages a 2x2 block.
        let rgb: Vec<u8> = [0, 10, 20, 30, 40, 50, 60, 70]
            .iter()
            .flat_map(|&v| [v, v, v])
            .collect();
        let (out, w, h) = downscale_rgb(&rgb, 4, 2, 2);
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, vec![25, 25, 25, 45, 45, 45]);
    }

    #[test]
    fn rgb_encode_matches_png_round_trip() {
        let rgb: Vec<u8> = (0..64 * 32 * 3).map(|i| (i % 251) as u8).collect();
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 64, 32);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&rgb).unwrap();
        }
        assert_eq!(
            encode_rgb(&rgb, 64, 32, 90).unwrap(),
            encode(&png_bytes, 90).unwrap()
        );
        assert!(encode_rgb(&rgb, 64, 31, 90).is_err());
    }
}
