//! Vanilla `text_display` shaping: JSON text components, `line_width` word wrap,
//! alignment, and raster bake into a single RGBA block texture plus background.
//!
//! Geometry units are font pixels; the world-space scale (0.025 blocks per font
//! pixel, i.e. 1/40) is applied by the caller when building the display quad.

use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::assets::{FontPack, TexImage, Texel};

pub const FONT_SCALE: f64 = 0.025;
pub const LINE_HEIGHT_PX: f32 = 9.0;
/// Vanilla `Font.lineHeight` advance: 9px glyphs + 1px leading.
pub const LINE_ADVANCE_PX: f32 = 10.0;
pub const BACKGROUND_PAD_PX: f32 = 1.0;
/// Bake texels per font pixel: italic shear moves in fractions of a pixel.
pub const OVERSAMPLE: usize = 4;

/// 16 vanilla `TextColor` names plus `#RRGGBB`.
pub fn parse_text_color(name: &str) -> Option<[u8; 3]> {
    let rgb = match name {
        "black" => [0x00, 0x00, 0x00],
        "dark_blue" => [0x00, 0x00, 0xAA],
        "dark_green" => [0x00, 0xAA, 0x00],
        "dark_aqua" => [0x00, 0xAA, 0xAA],
        "dark_red" => [0xAA, 0x00, 0x00],
        "dark_purple" => [0xAA, 0x00, 0xAA],
        "gold" => [0xFF, 0xAA, 0x00],
        "gray" => [0xAA, 0xAA, 0xAA],
        "dark_gray" => [0x55, 0x55, 0x55],
        "blue" => [0x55, 0x55, 0xFF],
        "green" => [0x55, 0xFF, 0x55],
        "aqua" => [0x55, 0xFF, 0xFF],
        "red" => [0xFF, 0x55, 0x55],
        "light_purple" => [0xFF, 0x55, 0xFF],
        "yellow" => [0xFF, 0xFF, 0x00],
        "white" => [0xFF, 0xFF, 0xFF],
        s if s.starts_with('#') && s.len() == 7 => {
            let h = |i: usize| {
                s.get(i..i + 2)
                    .and_then(|pair| u8::from_str_radix(pair, 16).ok())
                    .unwrap_or(255)
            };
            [h(1), h(3), h(5)]
        }
        _ => return None,
    };
    Some(rgb)
}

#[derive(Debug, Clone, Copy, Default)]
struct Style {
    color: [u8; 3],
    bold: bool,
    italic: bool,
    underlined: bool,
    strikethrough: bool,
    obfuscated: bool,
}

/// Fonts available to one bake: the default pack plus the per-component packs
/// (`minecraft:alt`, `minecraft:uniform`, ...) the caller resolved.
pub struct FontSet<'a> {
    pub default: &'a FontPack,
    pub extra: &'a FxHashMap<String, Arc<FontPack>>,
}

impl FontSet<'_> {
    /// Pack for a component `"font"` id; unknown ids fall back to default
    /// (vanilla falls back to the default font for missing ids too).
    fn pack_for(&self, id: Option<&str>) -> &FontPack {
        match id {
            Some(id) if id != "minecraft:default" && id != "default" => {
                if let Some(pack) = self.extra.get(id) {
                    return pack;
                }
                if !id.contains(':')
                    && let Some(pack) = self.extra.get(&format!("minecraft:{id}"))
                {
                    return pack;
                }
                self.default
            }
            _ => self.default,
        }
    }
}

#[derive(Debug, Clone)]
struct Run {
    text: String,
    style: Style,
    font: Option<String>,
}

fn parse_bool(v: Option<&serde_json::Value>) -> bool {
    match v {
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::String(s)) => s == "true",
        _ => false,
    }
}

fn emit(text: &str, style: Style, font: Option<&str>, out: &mut Vec<Run>, remaining: &mut usize) {
    let text: String = text.chars().take(*remaining).collect();
    *remaining -= text.chars().count();
    if !text.is_empty() {
        out.push(Run {
            text,
            style,
            font: font.map(str::to_owned),
        });
    }
}

fn collect_runs(
    val: &serde_json::Value,
    parent: Style,
    parent_font: Option<&str>,
    translations: &FxHashMap<String, String>,
    out: &mut Vec<Run>,
    remaining: &mut usize,
) {
    if *remaining == 0 {
        return;
    }
    *remaining -= 1;
    if let Some(s) = val.as_str() {
        emit(s, parent, parent_font, out, remaining);
        return;
    }
    if val.is_number() || val.is_boolean() {
        emit(&val.to_string(), parent, parent_font, out, remaining);
        return;
    }
    // Vanilla text components may be a bare list of components.
    if let Some(items) = val.as_array() {
        for sub in items {
            collect_runs(sub, parent, parent_font, translations, out, remaining);
        }
        return;
    }
    let Some(obj) = val.as_object() else {
        return;
    };
    let mut st = parent;
    let mut font = parent_font.map(str::to_owned);
    if let Some(c) = obj.get("color").and_then(|c| c.as_str())
        && let Some(rgb) = parse_text_color(c)
    {
        st.color = rgb;
    }
    if obj.contains_key("bold") {
        st.bold = parse_bool(obj.get("bold"));
    }
    if obj.contains_key("italic") {
        st.italic = parse_bool(obj.get("italic"));
    }
    if obj.contains_key("underlined") {
        st.underlined = parse_bool(obj.get("underlined"));
    }
    if obj.contains_key("strikethrough") {
        st.strikethrough = parse_bool(obj.get("strikethrough"));
    }
    if obj.contains_key("obfuscated") {
        st.obfuscated = parse_bool(obj.get("obfuscated"));
    }
    if let Some(id) = obj.get("font").and_then(|f| f.as_str()) {
        font = Some(id.to_owned());
    }
    if let Some(t) = obj.get("text").and_then(|t| t.as_str()) {
        emit(t, st, font.as_deref(), out, remaining);
    } else if let Some(key) = obj.get("translate").and_then(|t| t.as_str()) {
        let fallback = obj.get("fallback").and_then(|f| f.as_str()).unwrap_or(key);
        let mut format = translations.get(key).map_or(fallback, String::as_str);
        let args = obj.get("with").and_then(|v| v.as_array());
        let mut next_arg = 0;
        while *remaining > 0 {
            let Some(percent) = format.find('%') else {
                emit(format, st, font.as_deref(), out, remaining);
                break;
            };
            emit(&format[..percent], st, font.as_deref(), out, remaining);
            format = &format[percent + 1..];
            if let Some(rest) = format.strip_prefix('%') {
                emit("%", st, font.as_deref(), out, remaining);
                format = rest;
                continue;
            }
            let digits = format.bytes().take_while(u8::is_ascii_digit).count();
            let numbered = (digits > 0)
                .then(|| format[..digits].parse::<usize>().ok()?.checked_sub(1))
                .flatten()
                .zip(format[digits..].strip_prefix("$s"));
            let (index, rest) = if let Some(rest) = format.strip_prefix('s') {
                let index = next_arg;
                next_arg += 1;
                (index, rest)
            } else if let Some(position) = numbered {
                position
            } else {
                emit("%", st, font.as_deref(), out, remaining);
                continue;
            };
            if let Some(arg) = args.and_then(|args| args.get(index)) {
                collect_runs(arg, st, font.as_deref(), translations, out, remaining);
            }
            format = rest;
        }
    }
    if let Some(extra) = obj.get("extra").and_then(|e| e.as_array()) {
        for sub in extra {
            collect_runs(sub, st, font.as_deref(), translations, out, remaining);
        }
    }
}

/// Flat glyph with resolved advance, in font pixels.
#[derive(Debug, Clone)]
struct Shaped {
    ch: char,
    style: Style,
    font: Option<String>,
    advance: f32,
    space: bool,
}

/// Candidates for `obfuscated` swaps: ASCII letters/digits present in the font.
/// Vanilla swaps in a random glyph of the same font every tick (flicker); the
/// renderer bakes one deterministic frame seeded by the entity position.
const OBFUSCATE_CANDIDATES: &[u8] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn shape_runs(runs: &[Run], fonts: &FontSet, seed: u64) -> Vec<Shaped> {
    let mut out = Vec::new();
    let mut obf_index = 0u64;
    for run in runs {
        let pack = fonts.pack_for(run.font.as_deref());
        // shortcut: the swap pool comes from the run's own font when it has
        // ASCII glyphs, else the default font; not the client's exact pool.
        let pool: Vec<char> = OBFUSCATE_CANDIDATES
            .iter()
            .map(|&b| b as char)
            .filter(|&c| pack.has_glyph(c) || fonts.default.has_glyph(c))
            .collect();
        for ch in run.text.chars() {
            if ch == '\n' || ch == '\r' {
                out.push(Shaped {
                    ch: '\n',
                    style: run.style,
                    font: run.font.clone(),
                    advance: 0.0,
                    space: false,
                });
                continue;
            }
            if let Some(w) = pack
                .spaces
                .get(&ch)
                .or_else(|| fonts.default.spaces.get(&ch))
            {
                // GlyphInfo.getAdvance(bold): spaces widen by the bold offset too.
                out.push(Shaped {
                    ch,
                    style: run.style,
                    font: run.font.clone(),
                    advance: *w + if run.style.bold { 1.0 } else { 0.0 },
                    space: true,
                });
                continue;
            }
            // The swap keeps the original advance, so obfuscated text measures
            // exactly like the plain text.
            let mut glyph_ch = ch;
            if run.style.obfuscated && !pool.is_empty() {
                glyph_ch = pool[splitmix64(seed ^ obf_index) as usize % pool.len()];
                obf_index += 1;
            }
            let known = pack.has_glyph(glyph_ch) || fonts.default.has_glyph(glyph_ch);
            let base = if known {
                let src = if run.style.obfuscated { ch } else { glyph_ch };
                pack.glyph(src)
                    .or_else(|| fonts.default.glyph(src))
                    .map(|g| g.advance)
                    .unwrap_or(6.0)
            } else {
                6.0
            };
            out.push(Shaped {
                ch: if known { glyph_ch } else { '\u{fffd}' },
                style: run.style,
                font: run.font.clone(),
                advance: base + if run.style.bold { 1.0 } else { 0.0 },
                space: ch == ' ',
            });
        }
    }
    out
}

#[derive(Debug, Clone)]
struct BakedLine {
    pub glyphs: Vec<(Shaped, f32)>, // (glyph, x offset in px from line start)
    pub width: f32,
}

fn is_rtl(ch: char) -> bool {
    matches!(ch, '\u{0590}'..='\u{08FF}' | '\u{FB1D}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFF}')
}

/// Minimal bidi: within one laid-out line, reverse each maximal run of
/// Hebrew/Arabic chars into visual order (vanilla runs the full Unicode bidi
/// algorithm; this covers map labels without a bidi dependency).
/// shortcut: RTL runs only — no UBA neutrals, embedding levels or glyph
/// mirroring; upgrade to `unicode-bidi` when map text needs mixed-direction lines.
fn visual_reorder(glyphs: &mut [(Shaped, f32)]) {
    let mut i = 0;
    while i < glyphs.len() {
        if !is_rtl(glyphs[i].0.ch) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < glyphs.len() && is_rtl(glyphs[j].0.ch) {
            j += 1;
        }
        glyphs[i..j].reverse();
        i = j;
    }
    let mut x = 0.0f32;
    for (g, dx) in glyphs.iter_mut() {
        *dx = x;
        x += g.advance;
    }
}

/// Greedy word wrap matching vanilla `TextHandler`: break at spaces, split
/// words longer than the line.
fn wrap_paragraph(glyphs: &[Shaped], max_width: f32) -> Vec<BakedLine> {
    let mut lines = Vec::new();
    let mut cur: Vec<(Shaped, f32)> = Vec::new();
    let mut cur_w = 0.0f32;
    let mut word: Vec<Shaped> = Vec::new();
    let mut word_w = 0.0f32;

    let flush_word = |cur: &mut Vec<(Shaped, f32)>,
                      cur_w: &mut f32,
                      lines: &mut Vec<BakedLine>,
                      word: &mut Vec<Shaped>,
                      word_w: &mut f32| {
        if word.is_empty() {
            return;
        }
        if *word_w > max_width {
            // Word longer than the line: flush the current line, then hard-split.
            if !cur.is_empty() {
                lines.push(BakedLine {
                    glyphs: std::mem::take(cur),
                    width: *cur_w,
                });
                *cur_w = 0.0;
            }
            for g in word.drain(..) {
                if *cur_w + g.advance > max_width && !cur.is_empty() {
                    lines.push(BakedLine {
                        glyphs: std::mem::take(cur),
                        width: *cur_w,
                    });
                    *cur_w = 0.0;
                }
                cur.push((g.clone(), *cur_w));
                *cur_w += g.advance;
            }
            *word_w = 0.0;
            return;
        }
        if *cur_w + *word_w > max_width && !cur.is_empty() {
            lines.push(BakedLine {
                glyphs: std::mem::take(cur),
                width: *cur_w,
            });
            *cur_w = 0.0;
        }
        for g in word.drain(..) {
            cur.push((g.clone(), *cur_w));
            *cur_w += g.advance;
        }
        *word_w = 0.0;
    };

    for g in glyphs {
        if g.ch == ' ' {
            flush_word(&mut cur, &mut cur_w, &mut lines, &mut word, &mut word_w);
            if cur_w + g.advance > max_width && !cur.is_empty() {
                lines.push(BakedLine {
                    glyphs: std::mem::take(&mut cur),
                    width: cur_w,
                });
                cur_w = 0.0;
            } else {
                // Typed leading spaces stay, as in StringSplitter.
                cur.push((g.clone(), cur_w));
                cur_w += g.advance;
            }
            continue;
        }
        word.push(g.clone());
        word_w += g.advance;
    }
    flush_word(&mut cur, &mut cur_w, &mut lines, &mut word, &mut word_w);
    // StringSplitter drops the space a line breaks at: wrapped lines end at
    // their last glyph (right/centre alignment depends on it). The final
    // line keeps typed trailing spaces.
    for line in &mut lines {
        while line.glyphs.last().is_some_and(|(g, _)| g.ch == ' ') {
            let (_, x) = line.glyphs.pop().unwrap();
            line.width = x;
        }
    }
    lines.push(BakedLine {
        glyphs: cur,
        width: cur_w,
    });
    lines
}

#[derive(Debug, Clone)]
pub struct BakedText {
    pub tex: TexImage,
    pub width_px: f32,
    pub height_px: f32,
    pub(crate) limited: bool,
}

/// Layout + rasterize styled text. Returns the RGBA block texture (font pixels,
/// top-left origin), the content size, and whether any ink was drawn.
///
/// `seed` drives the deterministic `obfuscated` glyph swap (mixed from the
/// entity position by the caller); vanilla re-rolls it every tick (flicker).
pub fn bake_text(
    fonts: &FontSet,
    raw_json: &str,
    line_width: f32,
    alignment: &str,
    text_opacity: u8,
    shadow: bool,
    seed: u64,
) -> BakedText {
    let (shaped, limited) = shape_text(fonts, raw_json, [255; 3], seed);
    let mut baked = rasterize(fonts, shaped, line_width, alignment, text_opacity, shadow);
    baked.limited |= limited;
    baked
}

pub(crate) fn bake_sign_line(
    fonts: &FontSet,
    raw_json: &str,
    width: f32,
    color: [u8; 3],
    glowing: bool,
    seed: u64,
) -> BakedText {
    let mut used = 0.0;
    let shaped = shape_text(fonts, raw_json, color, seed)
        .0
        .into_iter()
        .take_while(|glyph| {
            used += glyph.advance;
            glyph.ch != '\n' && used <= width
        })
        .collect();
    let mut baked = rasterize(fonts, shaped, width, "center", 255, false);
    if glowing && baked.width_px > 0.0 {
        let tex = &mut baked.tex;
        let ink = tex.pix.clone();
        let outline = if color == [0; 3] {
            [240, 235, 204]
        } else {
            color.map(|c| c / 3)
        };
        let offset = OVERSAMPLE / 2;
        for y in 0..tex.h {
            for x in 0..tex.w {
                let idx = y * tex.w + x;
                if ink[idx].a == 0
                    && [
                        (x.saturating_sub(offset), y),
                        ((x + offset).min(tex.w - 1), y),
                        (x, y.saturating_sub(offset)),
                        (x, (y + offset).min(tex.h - 1)),
                    ]
                    .into_iter()
                    .any(|(nx, ny)| ink[ny * tex.w + nx].a > 12)
                {
                    tex.pix[idx] = Texel {
                        r: outline[0],
                        g: outline[1],
                        b: outline[2],
                        a: 255,
                    };
                }
            }
        }
    }
    baked
}

fn shape_text(fonts: &FontSet, raw_json: &str, color: [u8; 3], seed: u64) -> (Vec<Shaped>, bool) {
    let mut runs = Vec::new();
    let base = Style {
        color,
        ..Default::default()
    };
    let mut remaining = 1024;
    match serde_json::from_str::<serde_json::Value>(raw_json) {
        Ok(v) => collect_runs(
            &v,
            base,
            None,
            &fonts.default.translations,
            &mut runs,
            &mut remaining,
        ),
        Err(_) => emit(raw_json, base, None, &mut runs, &mut remaining),
    }
    (shape_runs(&runs, fonts, seed), remaining == 0)
}

fn rasterize(
    fonts: &FontSet,
    shaped: Vec<Shaped>,
    line_width: f32,
    alignment: &str,
    text_opacity: u8,
    shadow: bool,
) -> BakedText {
    let max_width = line_width.clamp(1.0, 1024.0);
    let mut lines: Vec<BakedLine> = Vec::new();
    let mut para: Vec<Shaped> = Vec::new();
    for g in shaped {
        if g.ch == '\n' {
            for l in wrap_paragraph(&para, max_width) {
                lines.push(l);
            }
            para.clear();
            continue;
        }
        para.push(g);
    }
    for l in wrap_paragraph(&para, max_width) {
        lines.push(l);
    }
    for line in &mut lines {
        visual_reorder(&mut line.glyphs);
    }
    if lines.is_empty() {
        lines.push(BakedLine {
            glyphs: Vec::new(),
            width: 0.0,
        });
    }

    let block_w = lines
        .iter()
        .map(|l| l.width)
        .fold(0.0f32, f32::max)
        .min(1024.0);
    // +2px right/bottom margin for bold/shadow/italic overhang.
    let tex_w = (block_w.ceil() as usize + 2) * OVERSAMPLE;
    let line_limit = 64.min((1 << 20) / tex_w / (10 * OVERSAMPLE));
    let limited = lines.len() > line_limit || line_width > max_width;
    lines.truncate(line_limit);
    // Vanilla: lineHeight 9 + 1 leading per line, block height lines*10
    // (measured against the client: one line's background is 11px tall).
    let block_h = lines.len() as f32 * LINE_ADVANCE_PX;
    let tex_h = (block_h.ceil() as usize + 2) * OVERSAMPLE;
    let mut pix = vec![
        Texel {
            r: 0,
            g: 0,
            b: 0,
            a: 0,
        };
        tex_w * tex_h
    ];

    let alpha = match text_opacity {
        // Vanilla TextDisplay (`text_opacity`): values up to 3 render fully
        // opaque, values 4..=26 discard the text entirely.
        0..=3 => 1.0,
        4..=26 => 0.0,
        _ => text_opacity as f32 / 255.0,
    };
    let put = |pix: &mut [Texel], x: i32, y: i32, r: u8, g: u8, b: u8, a: u8| {
        if x < 0 || y < 0 || x >= tex_w as i32 || y >= tex_h as i32 || a == 0 {
            return;
        }
        let i = y as usize * tex_w + x as usize;
        // Normal-over compositing for overlapping bold/shadow copies.
        let sa = a as f32 / 255.0;
        let da = pix[i].a as f32 / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 0.0 {
            return;
        }
        let f = |s: u8, d: u8| ((s as f32 * sa + d as f32 * da * (1.0 - sa)) / out_a) as u8;
        pix[i] = Texel {
            r: f(r, pix[i].r),
            g: f(g, pix[i].g),
            b: f(b, pix[i].b),
            a: (out_a * 255.0) as u8,
        };
    };
    // Fills the bake texels whose centres fall in the font-pixel rect; italic
    // shears each texel row by BakedGlyph's 1 - 0.25 * (y - line top).
    let k = OVERSAMPLE as f32;
    let fill = |pix: &mut [Texel],
                x: f32,
                y: f32,
                w: f32,
                h: f32,
                italic: Option<f32>,
                col: [u8; 3],
                a: u8| {
        let ty0 = (y * k - 0.5).ceil() as i32;
        let ty1 = ((y + h) * k - 0.5).ceil() as i32;
        for ty in ty0.max(0)..ty1.min(tex_h as i32) {
            let shift = italic.map_or(0.0, |top| 1.0 - 0.25 * ((ty as f32 + 0.5) / k - top));
            let tx0 = ((x + shift) * k - 0.5).ceil() as i32;
            let tx1 = ((x + shift + w) * k - 0.5).ceil() as i32;
            for tx in tx0.max(0)..tx1.min(tex_w as i32) {
                put(pix, tx, ty, col[0], col[1], col[2], a);
            }
        }
    };

    for (li, line) in lines.iter().enumerate() {
        let x0 = match alignment {
            "left" => 0.0,
            "right" => block_w - line.width,
            _ => (block_w - line.width) * 0.5,
        };
        let top = li as f32 * LINE_ADVANCE_PX;
        for (g, dx) in &line.glyphs {
            if g.space || g.ch == '\n' {
                continue;
            }
            let pack = fonts.pack_for(g.font.as_deref());
            // shortcut: per-glyph fallback to the default font instead of
            // vanilla's missing-glyph box; revisit if tofu diagnostics
            // need the box back.
            let Some(gl) = pack.glyph(g.ch).or_else(|| fonts.default.glyph(g.ch)) else {
                // Vanilla's missing glyph is an outlined box.
                let a = (alpha * 255.0) as u8;
                for (x, y, w, h) in [
                    (0.0, 0.0, 5.0, 1.0),
                    (0.0, 6.0, 5.0, 1.0),
                    (0.0, 1.0, 1.0, 5.0),
                    (4.0, 1.0, 1.0, 5.0),
                ] {
                    fill(&mut pix, x0 + dx + x, top + y, w, h, None, g.style.color, a);
                }
                continue;
            };
            let baseline = top + 7.0;
            let gx = x0 + dx;
            // Vanilla draws each glyph as one quad over its cell, sampled
            // nearest: a texel covers `scale` font pixels (unifont 0.5).
            let italic = g.style.italic.then_some(top);
            let draw_glyph = |pix: &mut [Texel], ox: f32, oy: f32, col: [u8; 3], a_mul: f32| {
                let t = &gl.tex;
                let cx0 = (gl.u0 * t.w as f32).round() as usize;
                let cy0 = (gl.v0 * t.h as f32).round() as usize;
                let cw = ((gl.u1 - gl.u0) * t.w as f32).round() as usize;
                let ch = ((gl.v1 - gl.v0) * t.h as f32).round() as usize;
                let sc = gl.scale;
                for cy in 0..ch {
                    for cx in 0..cw {
                        let tx = &t.pix[(cy0 + cy) * t.w + cx0 + cx];
                        if tx.a < 128 {
                            continue;
                        }
                        let y0 = baseline - gl.ascent + cy as f32 * sc + oy;
                        let x0 = gx + cx as f32 * sc + ox;
                        fill(
                            pix,
                            x0,
                            y0,
                            sc,
                            sc,
                            italic,
                            col,
                            (tx.a as f32 * a_mul) as u8,
                        );
                    }
                }
            };
            if shadow {
                let sc = [
                    g.style.color[0] / 4,
                    g.style.color[1] / 4,
                    g.style.color[2] / 4,
                ];
                draw_glyph(&mut pix, 1.0, 1.0, sc, alpha);
                if g.style.bold {
                    draw_glyph(&mut pix, 2.0, 1.0, sc, alpha);
                }
            }
            draw_glyph(&mut pix, 0.0, 0.0, g.style.color, alpha);
            if g.style.bold {
                draw_glyph(&mut pix, 1.0, 0.0, g.style.color, alpha);
            }
            // Decorations span the glyph advance.
            let deco = |pix: &mut [Texel], y: f32, col: [u8; 3], a_mul: f32| {
                fill(
                    pix,
                    gx,
                    y,
                    g.advance,
                    1.0,
                    italic,
                    col,
                    (255.0 * a_mul) as u8,
                );
            };
            if shadow {
                let sc = [
                    g.style.color[0] / 4,
                    g.style.color[1] / 4,
                    g.style.color[2] / 4,
                ];
                if g.style.underlined {
                    deco(&mut pix, baseline + 2.0, sc, alpha);
                }
                if g.style.strikethrough {
                    deco(&mut pix, baseline - 3.0 + 1.0, sc, alpha);
                }
            }
            if g.style.underlined {
                deco(&mut pix, baseline + 1.0, g.style.color, alpha);
            }
            if g.style.strikethrough {
                deco(&mut pix, baseline - 3.0, g.style.color, alpha);
            }
        }
    }

    let has_translucent = pix.iter().any(|t| t.a > 0 && t.a < 255);
    BakedText {
        tex: TexImage {
            mips: Default::default(),
            w: tex_w,
            h: tex_h,
            pix,
            has_transparent: true,
            has_translucent,
        },
        width_px: block_w,
        height_px: block_h,
        limited,
    }
}

pub(crate) fn with_background(baked: BakedText, bg: Texel) -> TexImage {
    let width = ((baked.width_px + 1.0) * OVERSAMPLE as f32).ceil() as usize;
    let height = ((baked.height_px + 1.0) * OVERSAMPLE as f32).ceil() as usize;
    let mut pix = vec![bg; width * height];
    for (y, row) in pix.chunks_exact_mut(width).enumerate().skip(OVERSAMPLE) {
        for (x, pixel) in row.iter_mut().enumerate().skip(OVERSAMPLE) {
            let ink = baked.tex.pix[(y - OVERSAMPLE) * baked.tex.w + x - OVERSAMPLE];
            let src = u32::from(ink.a) * 255;
            let dst = u32::from(bg.a) * (255 - u32::from(ink.a));
            let mix = |front, back| {
                ((u32::from(front) * src + u32::from(back) * dst) / (src + dst)) as u8
            };
            *pixel = Texel {
                r: mix(ink.r, bg.r),
                g: mix(ink.g, bg.g),
                b: mix(ink.b, bg.b),
                a: ((src + dst + 127) / 255) as u8,
            };
        }
    }
    TexImage {
        mips: Default::default(),
        w: width,
        h: height,
        pix,
        has_transparent: bg.a < 255,
        has_translucent: bg.a < 255,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_and_hex_colors_parse() {
        assert_eq!(parse_text_color("red"), Some([0xFF, 0x55, 0x55]));
        assert_eq!(parse_text_color("#CC1E1E"), Some([0xCC, 0x1E, 0x1E]));
        assert_eq!(parse_text_color("nope"), None);
    }

    #[test]
    fn rtl_runs_reverse_in_visual_order() {
        let st = Style {
            color: [255, 255, 255],
            ..Default::default()
        };
        let mk = |ch: char| {
            (
                Shaped {
                    ch,
                    style: st,
                    font: None,
                    advance: 8.0,
                    space: false,
                },
                0.0,
            )
        };
        // Logical "aאבb" paints as "aבאb"; offsets follow the visual order.
        let mut glyphs = vec![mk('a'), mk('א'), mk('ב'), mk('b')];
        visual_reorder(&mut glyphs);
        let order: String = glyphs.iter().map(|(g, _)| g.ch).collect();
        assert_eq!(order, "aבאb");
        let xs: Vec<f32> = glyphs.iter().map(|(_, x)| *x).collect();
        assert_eq!(xs, vec![0.0, 8.0, 16.0, 24.0]);
    }

    #[test]
    fn wrap_splits_long_words_and_breaks_at_spaces() {
        let st = Style {
            color: [255, 255, 255],
            ..Default::default()
        };
        let mk = |ch: char| Shaped {
            ch,
            style: st,
            font: None,
            advance: 8.0,
            space: ch == ' ',
        };
        let para: Vec<Shaped> = "ab cd".chars().map(mk).collect();
        let lines = wrap_paragraph(&para, 20.0);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].width, 16.0);
        let long: Vec<Shaped> = "abcdef".chars().map(mk).collect();
        let lines = wrap_paragraph(&long, 20.0);
        assert_eq!(lines.len(), 3);
    }
}
