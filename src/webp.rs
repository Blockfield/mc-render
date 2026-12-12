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
    let encoder = match info.color_type {
        png::ColorType::Rgb => Encoder::from_rgb(&pixels, w, h),
        png::ColorType::Rgba => Encoder::from_rgba(&pixels, w, h),
        _ => return Err("expected RGB or RGBA".into()),
    };
    let mut config = WebPConfig::new().map_err(|_| "WebP initialization failed")?;
    config.quality = f32::from(quality);
    config.method = 0;
    config.thread_level = 0;
    encoder
        .encode_advanced(&config)
        .map(|bytes| bytes.to_vec())
        .map_err(|e| format!("WebP: {e:?}"))
}
