fn main() {
    let data = std::fs::read("/tmp/opencode/render-assets.zip").unwrap();
    let pack = mc_render::assets::AssetPack::from_bytes(data).unwrap();
    let font = pack.font().unwrap();
    println!("spaces: {:?}", font.spaces);
    for ch in ['e', 'a', 'H'] {
        let g = font.glyphs.get(&ch).unwrap();
        let t = &g.tex;
        let cw = (t.w as f32 * (g.u1 - g.u0)).round() as usize;
        let chh = (t.h as f32 * (g.v1 - g.v0)).round() as usize;
        let x0 = (t.w as f32 * g.u0).round() as usize;
        let y0 = (t.h as f32 * g.v0).round() as usize;
        println!(
            "--- {:?} advance={} cell={}x{} at ({},{}) tex={}x{}",
            ch, g.advance, cw, chh, x0, y0, t.w, t.h
        );
        for y in 0..chh {
            let mut row = String::new();
            for x in 0..cw {
                let p = &t.pix[(y0 + y) * t.w + (x0 + x)];
                row.push(if p.a > 0 && (p.r > 0 || p.g > 0 || p.b > 0) {
                    '#'
                } else {
                    '.'
                });
            }
            println!("{}", row);
        }
    }
}
