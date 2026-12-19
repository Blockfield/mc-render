//! Size-capped Minecraft Anvil (.mca) and NBT parser.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use flate2::read::{GzDecoder, ZlibDecoder};
use rustc_hash::FxHashMap;

pub const MAX_REGION_BYTES: usize = 32 << 20;
pub const MAX_CHUNK_NBT: usize = 8 << 20;
pub(crate) const MAX_EXTERNAL_BYTES: usize = MAX_CHUNK_NBT + (64 << 10);
/// Per region file: decompressed chunk bytes plus parsed values, so one
/// 32 MiB region cannot inflate without bound while large maps still load whole.
pub const MAX_REGION_NBT: usize = 256 << 20;
const MAX_NBT_DEPTH: usize = 64;

// Java NBT strings store supplementary characters as CESU-8 surrogate pairs.
fn decode_modified_utf8(mut bytes: &[u8]) -> String {
    let mut utf16 = Vec::with_capacity(bytes.len());
    while !bytes.is_empty() {
        match bytes {
            [0xc0, 0x80, rest @ ..] => {
                utf16.push(0);
                bytes = rest;
            }
            [0xed, high @ 0xa0..=0xbf, low @ 0x80..=0xbf, rest @ ..] => {
                utf16.push(0xd000 | (u16::from(high & 0x3f) << 6) | u16::from(low & 0x3f));
                bytes = rest;
            }
            _ => {
                let chunk = bytes.utf8_chunks().next().expect("nonempty NBT string");
                utf16.extend(chunk.valid().encode_utf16());
                let consumed = if chunk.valid().is_empty() {
                    utf16.push(0xfffd);
                    chunk.invalid().len()
                } else {
                    chunk.valid().len()
                };
                bytes = &bytes[consumed..];
            }
        }
    }
    String::from_utf16_lossy(&utf16)
}

#[derive(Debug)]
pub enum NbtValue {
    Byte(i8),
    Short(i16),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    /// Only 2048-byte Anvil light nibble arrays are retained; other byte arrays are skipped.
    LightArray(Box<[u8; 2048]>),
    Skipped,
    String(String),
    List(Vec<NbtValue>),
    Compound(FxHashMap<String, NbtValue>),
    LongArray(Vec<i64>),
}

impl NbtValue {
    #[inline]
    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::Byte(v) => Some(i32::from(v)),
            Self::Short(v) => Some(i32::from(v)),
            Self::Int(v) => Some(v),
            Self::Long(v) => i32::try_from(v).ok(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(f64::from(v)),
            Self::Double(v) => Some(v),
            Self::Int(v) => Some(f64::from(v)),
            Self::Long(v) => Some(v as f64),
            Self::Byte(v) => Some(f64::from(v)),
            Self::Short(v) => Some(f64::from(v)),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_list(&self) -> Option<&[NbtValue]> {
        match self {
            Self::List(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_compound(&self) -> Option<&FxHashMap<String, NbtValue>> {
        match self {
            Self::Compound(m) => Some(m),
            _ => None,
        }
    }

    #[inline]
    pub fn as_long_array(&self) -> Option<&[i64]> {
        match self {
            Self::LongArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn take_light_array(&mut self) -> Option<Box<[u8; 2048]>> {
        match std::mem::replace(self, Self::Skipped) {
            Self::LightArray(arr) => Some(arr),
            other => {
                *self = other;
                None
            }
        }
    }
}

pub struct NbtBudget {
    pub left: usize,
}

impl NbtBudget {
    pub fn new(limit: usize) -> Self {
        Self { left: limit }
    }

    #[inline]
    pub fn take(&mut self, n: usize) -> Result<(), &'static str> {
        if n > self.left {
            self.left = 0;
            return Err("nbt budget exceeded");
        }
        self.left -= n;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_region_chunk(
    chunk: &[u8],
    cx: i32,
    cz: i32,
    budget: &mut NbtBudget,
    decomp_buf: &mut Vec<u8>,
    external: &mut impl FnMut(i32, i32) -> Result<Vec<u8>, String>,
    want: &mut impl FnMut(i32, i32, Check<'_>) -> bool,
) -> (ContentId, Result<FxHashMap<String, NbtValue>, String>) {
    let mut content = ContentId::default();
    let root = (|| {
        let (compression, inline) = (chunk[0], &chunk[1..]);
        let sidecar;
        let payload = if compression & 0x80 != 0 {
            if !inline.is_empty() {
                return Err("external chunk has an inline payload".to_owned());
            }
            sidecar = external(cx, cz)?;
            sidecar.as_slice()
        } else {
            inline
        };
        content.raw = raw_hash(compression, payload);
        if !want(cx, cz, Check::Raw(content.raw)) {
            return Err(String::new());
        }
        decomp_buf.clear();
        decompress_chunk(compression & 0x7f, payload, budget, decomp_buf)
            .map_err(|reason| format!("{reason} (compression {})", compression & 0x7f))?;
        content = ContentId {
            raw: content.raw,
            ..content_id(decomp_buf)
        };
        if !want(cx, cz, Check::Content(&content)) {
            return Err(String::new());
        }
        let root = parse_chunk_nbt(decomp_buf, budget)
            .map_err(|reason| format!("invalid NBT: {reason}"))?;
        for (key, expected) in [("xPos", cx), ("zPos", cz)] {
            if let Some(value) = root.get(key)
                && value.as_i32() != Some(expected)
            {
                return Err(format!("{key} does not match the region slot"));
            }
        }
        Ok(root)
    })();
    (content, root)
}

/// Walks the chunks of one region file. Skips chunks `keep` rejects by
/// position before reading them, and decodes only chunks `want` accepts by position and
/// content identity; unreadable slots reach `want` with a zero identity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_region_filtered(
    data: &[u8],
    (rx, rz): (i32, i32),
    budget: &mut NbtBudget,
    deadline: Option<std::time::Instant>,
    near_eye: Option<[f64; 2]>,
    mut external: impl FnMut(i32, i32) -> Result<Vec<u8>, String>,
    mut keep: impl FnMut(i32, i32) -> bool,
    mut want: impl FnMut(i32, i32, Check<'_>) -> bool,
    mut ingest: impl FnMut(i32, i32, ContentId, Result<FxHashMap<String, NbtValue>, String>) -> bool,
) {
    let mut slots: Vec<(usize, usize, i32, i32)> = Vec::new();
    for (i, entry) in data[..4096].as_chunks::<4>().0.iter().enumerate() {
        let offset = u32::from_be_bytes([0, entry[0], entry[1], entry[2]]) as usize;
        let sectors = usize::from(entry[3]);
        if offset == 0 && sectors == 0 {
            continue;
        }
        let cx = rx * 32 + (i % 32) as i32;
        let cz = rz * 32 + (i / 32) as i32;
        if keep(cx, cz) {
            slots.push((offset, sectors, cx, cz));
        }
    }
    if let Some([ex, ez]) = near_eye {
        slots.sort_unstable_by_key(|&(_, _, cx, cz)| {
            let dx = f64::from(cx * 16 + 8) - ex;
            let dz = f64::from(cz * 16 + 8) - ez;
            (dx * dx + dz * dz).to_bits()
        });
    }
    let mut decomp_buf = Vec::with_capacity(65536);
    let mut done = 0usize;
    for (offset, sectors, cx, cz) in slots {
        if done > 0 && deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            break;
        }
        let (content, root) = if offset < 2 || sectors == 0 {
            (
                ContentId::default(),
                Err("invalid region sector location".to_owned()),
            )
        } else {
            let start = offset * 4096;
            match data.get(start..start + 4) {
                None => (ContentId::default(), Err("missing chunk length".to_owned())),
                Some(len_bytes) => {
                    let length = u32::from_be_bytes(len_bytes.try_into().unwrap()) as usize;
                    if length == 0 || length > sectors * 4096 - 4 {
                        (ContentId::default(), Err("invalid chunk length".to_owned()))
                    } else {
                        match data.get(start + 4..start + 4 + length) {
                            None => (
                                ContentId::default(),
                                Err("truncated chunk payload".to_owned()),
                            ),
                            Some(chunk) => decode_region_chunk(
                                chunk,
                                cx,
                                cz,
                                budget,
                                &mut decomp_buf,
                                &mut external,
                                &mut want,
                            ),
                        }
                    }
                }
            }
        };
        if matches!(&root, Err(e) if e.is_empty()) {
            continue;
        }
        done += 1;
        if !ingest(cx, cz, content, root) || budget.left == 0 {
            break;
        }
    }
}

/// Walks the chunks of an on-disk region file, reading only the 4 KiB offset table
/// and the sectors of chunks `keep` accepts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_region_file_filtered(
    path: &Path,
    (rx, rz): (i32, i32),
    budget: &mut NbtBudget,
    deadline: Option<std::time::Instant>,
    near_eye: Option<[f64; 2]>,
    mut external: impl FnMut(i32, i32) -> Result<Vec<u8>, String>,
    mut keep: impl FnMut(i32, i32) -> bool,
    mut want: impl FnMut(i32, i32, Check<'_>) -> bool,
    mut ingest: impl FnMut(i32, i32, ContentId, Result<FxHashMap<String, NbtValue>, String>) -> bool,
) -> Result<(), String> {
    let mut file = File::open(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|err| format!("{}: {err}", path.display()))?
        .len() as usize;
    if file_len == 0 {
        return Ok(());
    }
    if file_len > MAX_REGION_BYTES {
        return Err(format!(
            "{}: file exceeds {MAX_REGION_BYTES} bytes",
            path.display()
        ));
    }
    if file_len < 8192 {
        return Err("truncated region header".to_owned());
    }
    let mut header = [0u8; 4096];
    file.read_exact(&mut header)
        .map_err(|err| format!("{}: {err}", path.display()))?;
    let mut slots: Vec<(usize, usize, i32, i32)> = Vec::new();
    for (i, entry) in header.as_chunks::<4>().0.iter().enumerate() {
        let offset = u32::from_be_bytes([0, entry[0], entry[1], entry[2]]) as usize;
        let sectors = usize::from(entry[3]);
        if offset == 0 && sectors == 0 {
            continue;
        }
        let cx = rx * 32 + (i % 32) as i32;
        let cz = rz * 32 + (i / 32) as i32;
        if keep(cx, cz) {
            slots.push((offset, sectors, cx, cz));
        }
    }
    if let Some([ex, ez]) = near_eye
        && deadline.is_some()
    {
        slots.sort_unstable_by_key(|&(_, _, cx, cz)| {
            let dx = f64::from(cx * 16 + 8) - ex;
            let dz = f64::from(cz * 16 + 8) - ez;
            (dx * dx + dz * dz).to_bits()
        });
    } else {
        slots.sort_unstable_by_key(|&(offset, _, _, _)| offset);
    }
    let mut sector_buf = Vec::with_capacity(65536);
    let mut decomp_buf = Vec::with_capacity(65536);
    let mut done = 0usize;
    for (offset, sectors, cx, cz) in slots {
        if done > 0 && deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            break;
        }
        let (content, root) = if offset < 2 || sectors == 0 {
            (
                ContentId::default(),
                Err("invalid region sector location".to_owned()),
            )
        } else {
            let start = offset * 4096;
            if start + 4 > file_len {
                (ContentId::default(), Err("missing chunk length".to_owned()))
            } else {
                let mut len_bytes = [0u8; 4];
                if let Err(err) = file
                    .seek(SeekFrom::Start(start as u64))
                    .and_then(|_| file.read_exact(&mut len_bytes))
                {
                    (ContentId::default(), Err(err.to_string()))
                } else {
                    let length = u32::from_be_bytes(len_bytes) as usize;
                    if length == 0 || length > sectors * 4096 - 4 {
                        (ContentId::default(), Err("invalid chunk length".to_owned()))
                    } else if start + 4 + length > file_len {
                        (
                            ContentId::default(),
                            Err("truncated chunk payload".to_owned()),
                        )
                    } else {
                        sector_buf.resize(length, 0);
                        if let Err(err) = file.read_exact(&mut sector_buf) {
                            (ContentId::default(), Err(err.to_string()))
                        } else {
                            decode_region_chunk(
                                &sector_buf,
                                cx,
                                cz,
                                budget,
                                &mut decomp_buf,
                                &mut external,
                                &mut want,
                            )
                        }
                    }
                }
            }
        };
        if matches!(&root, Err(e) if e.is_empty()) {
            continue;
        }
        done += 1;
        if !ingest(cx, cz, content, root) || budget.left == 0 {
            break;
        }
    }
    Ok(())
}

/// Root tags a frame reads from region and entity chunks. The first save
/// after a map opens rewrites every loaded chunk: new timestamps,
/// heightmaps, tick lists, status and key order, palettes repacked in
/// first-use order, and light the server computed. Only blocks, biomes,
/// block entities, attachments and entities count; light is recomputed
/// around any changed chunk anyway.
const TRACK_CURVES: &[u8] = crate::track_curves::ATTACHMENT.as_bytes();

/// Root lists of block entities and entities.
fn is_object_list(key: &[u8]) -> bool {
    matches!(key, b"block_entities" | b"Entities" | b"entities")
}

/// Block entities a frame draws: vanilla ones and signs of any namespace.
fn drawn_block_entity(id: &[u8]) -> bool {
    match id.iter().rposition(|&b| b == b':') {
        None => true,
        Some(i) => {
            id.starts_with(b"minecraft:") || matches!(&id[i + 1..], b"sign" | b"hanging_sign")
        }
    }
}

/// Block entity keys `world` and `block_entity` read.
const DRAWN_BLOCK_ENTITY_KEYS: [&[u8]; 12] = [
    b"id",
    b"x",
    b"y",
    b"z",
    b"front_text",
    b"back_text",
    b"patterns",
    b"sherds",
    b"Items",
    b"SpawnData",
    b"facing",
    b"blockState",
];

/// Entity state a save rewrites but a frame does not draw.
const VOLATILE_ENTITY_KEYS: [&[u8]; 16] = [
    b"Motion",
    b"FallDistance",
    b"fall_distance",
    b"Fire",
    b"Air",
    b"OnGround",
    b"PortalCooldown",
    b"TicksFrozen",
    b"HurtTime",
    b"HurtByTimestamp",
    b"DeathTime",
    b"Brain",
    b"Attributes",
    b"attributes",
    b"Health",
    b"AbsorptionAmount",
];

const DRAWN_TAGS: [&[u8]; 5] = [
    b"sections",
    b"block_entities",
    b"fabric:attachments",
    b"Entities",
    b"entities",
];

/// [`ContentId::all`] of a chunk without drawn content, such as an entity
/// chunk with an empty list.
pub(crate) const EMPTY_CONTENT: u64 = 1;

/// Identity of a stored chunk's content as a frame sees it: the drawn root
/// tags ([`DRAWN_TAGS`]), with compound keys in sorted order, paletted
/// containers by their decoded cells, section light left out and of
/// `fabric:attachments` only the track curves, so a reloaded package keeps
/// the meshes and parsed data of chunks a save only re-serialized.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ContentId {
    /// Hash of all drawn tags; never 0 for a stored chunk.
    pub all: u64,
    /// Hash per [`DRAWN_TAGS`] entry; 0 when absent or unparsed.
    pub tags: [u64; DRAWN_TAGS.len()],
    /// Hash of the stored (compressed) bytes: a chunk a save did not
    /// rewrite keeps them, and its content need not be decoded.
    pub raw: u64,
}

/// What [`parse_region_filtered`] asks `want` about a chunk: first its
/// stored bytes, then, unless rejected, its decoded content.
#[derive(Clone, Copy)]
pub(crate) enum Check<'a> {
    Raw(u64),
    Content(&'a ContentId),
}

fn raw_hash(compression: u8, payload: &[u8]) -> u64 {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    h.write_u8(compression);
    h.write_usize(payload.len());
    h.write(payload);
    h.finish() | 1
}

impl ContentId {
    /// Names of the drawn tags whose content differs from `other`.
    pub fn differing(&self, other: &Self) -> impl Iterator<Item = &'static str> + '_ {
        let other = other.tags;
        DRAWN_TAGS
            .iter()
            .zip(self.tags.iter().zip(other))
            .filter(|(_, (a, b))| **a != *b)
            .map(|(name, _)| std::str::from_utf8(name).unwrap_or("?"))
    }
}

/// [`ContentId`] of decompressed chunk NBT. NBT that does not parse hashes
/// as raw bytes with no per-tag hashes.
pub(crate) fn content_id(nbt: &[u8]) -> ContentId {
    use std::hash::Hasher;
    let canonical = (|| {
        let mut c = Skim { b: nbt, off: 0 };
        if c.u8()? != 10 {
            return None;
        }
        let n = c.u16()? as usize;
        c.take(n)?;
        let mut tags = [0u64; DRAWN_TAGS.len()];
        loop {
            let tag = c.u8()?;
            if tag == 0 {
                break;
            }
            let n = c.u16()? as usize;
            let name = c.take(n)?;
            let h = c.payload(tag, 0, name)?;
            if h != 0
                && let Some(i) = DRAWN_TAGS.iter().position(|t| *t == name)
            {
                let mut t = rustc_hash::FxHasher::default();
                t.write_u8(tag);
                t.write_u64(h);
                tags[i] = t.finish() | 1;
            }
        }
        if tags.iter().all(|&t| t == 0) {
            return Some(ContentId {
                all: EMPTY_CONTENT,
                tags,
                raw: 0,
            });
        }
        let mut h = rustc_hash::FxHasher::default();
        for (name, sub) in DRAWN_TAGS.iter().zip(tags) {
            if sub != 0 {
                h.write(name);
                h.write_u64(sub);
            }
        }
        Some(ContentId {
            all: h.finish(),
            tags,
            raw: 0,
        })
    })();
    let mut id = canonical.unwrap_or_else(|| {
        let mut h = rustc_hash::FxHasher::default();
        h.write_usize(nbt.len());
        h.write(nbt);
        ContentId {
            all: h.finish(),
            tags: [0; DRAWN_TAGS.len()],
            raw: 0,
        }
    });
    // Never 0: 0 marks a chunk without stored terrain.
    id.all |= 1;
    id
}

#[cfg(test)]
pub(crate) fn content_hash(nbt: &[u8]) -> u64 {
    content_id(nbt).all
}

/// Allocation-light NBT walker for [`content_hash`].
struct Skim<'a> {
    b: &'a [u8],
    off: usize,
}

impl<'a> Skim<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let out = self.b.get(self.off..self.off.checked_add(n)?)?;
        self.off += n;
        Some(out)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|b| u16::from_be_bytes([b[0], b[1]]))
    }

    fn i32(&mut self) -> Option<i32> {
        self.take(4)
            .map(|b| i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Hash of one payload under `key`; compounds hash their entries in key
    /// order.
    fn payload(&mut self, tag: u8, depth: usize, key: &[u8]) -> Option<u64> {
        use std::hash::Hasher;
        if depth > 512 {
            return None;
        }
        let mut h = rustc_hash::FxHasher::default();
        h.write_u8(tag);
        let fixed = |len: usize, s: &mut Self, h: &mut rustc_hash::FxHasher| {
            h.write(s.take(len)?);
            Some(())
        };
        match tag {
            1 => fixed(1, self, &mut h)?,
            2 => fixed(2, self, &mut h)?,
            3 | 5 => fixed(4, self, &mut h)?,
            4 | 6 => fixed(8, self, &mut h)?,
            7 | 11 | 12 => {
                let n = usize::try_from(self.i32()?).ok()?;
                let unit = match tag {
                    7 => 1,
                    11 => 4,
                    _ => 8,
                };
                h.write_usize(n);
                h.write(self.take(n.checked_mul(unit)?)?);
            }
            8 => {
                let n = self.u16()? as usize;
                h.write(self.take(n)?);
            }
            9 => {
                let (inner, mut items) = self.list(depth, key)?;
                if depth == 0 && is_object_list(key) {
                    // Saves write block entities and entities in hash-map
                    // order; skipped objects hash to 0.
                    items.retain(|&h| h != 0);
                    items.sort_unstable();
                    if items.is_empty() {
                        // An empty list is no list.
                        return Some(0);
                    }
                }
                // Empty lists are written with element type End or the
                // element type they would hold.
                if !items.is_empty() {
                    h.write_u8(inner);
                }
                h.write_usize(items.len());
                for item in items {
                    h.write_u64(item);
                }
            }
            10 => {
                let mut entries: Vec<(&[u8], u64)> = Vec::new();
                let mut palette = None;
                let mut data = None;
                let mut id: Option<&[u8]> = None;
                loop {
                    let inner = self.u8()?;
                    if inner == 0 {
                        break;
                    }
                    let n = self.u16()? as usize;
                    let name = self.take(n)?;
                    if name == b"id" && inner == 8 && depth == 1 {
                        id = self.b.get(self.off + 2..).and_then(|rest| {
                            let len = u16::from_be_bytes([*rest.first()?, *rest.get(1)?]);
                            rest.get(..usize::from(len))
                        });
                    }
                    if name == b"palette" && inner == 9 {
                        palette = Some(self.list(depth, name)?.1);
                    } else if name == b"data" && inner == 12 {
                        let n = usize::try_from(self.i32()?).ok()?;
                        data = Some(self.take(n.checked_mul(8)?)?);
                    } else if name == b"SkyLight" || name == b"BlockLight" {
                        self.payload(inner, depth + 1, name)?;
                    } else {
                        entries.push((name, self.payload(inner, depth + 1, name)?));
                    }
                }
                if depth == 1 && key == b"block_entities" {
                    if !drawn_block_entity(id.unwrap_or_default()) {
                        return Some(0);
                    }
                    entries.retain(|(name, _)| DRAWN_BLOCK_ENTITY_KEYS.contains(name));
                } else if depth == 1 && is_object_list(key) {
                    entries.retain(|(name, _)| !VOLATILE_ENTITY_KEYS.contains(name));
                }
                if depth == 0 && key == b"fabric:attachments" {
                    // Other mods' attachments draw nothing.
                    entries.retain(|(name, _)| *name == TRACK_CURVES);
                }
                if let Some(palette) = palette {
                    let (cells, min_bits) = if key == b"biomes" { (64, 1) } else { (4096, 4) };
                    entries.push((b"cells", cells_hash(&palette, data, cells, min_bits)?));
                } else if let Some(data) = data {
                    let mut d = rustc_hash::FxHasher::default();
                    d.write(data);
                    entries.push((b"data", d.finish()));
                }
                entries.sort_unstable();
                for (name, sub) in entries {
                    h.write(name);
                    h.write_u64(sub);
                }
            }
            _ => return None,
        }
        Some(h.finish())
    }

    /// Element type and per-element hashes of a list payload.
    /// Items of a list under `key` reach [`Self::payload`] with that key.
    fn list(&mut self, depth: usize, key: &[u8]) -> Option<(u8, Vec<u64>)> {
        let inner = self.u8()?;
        let n = usize::try_from(self.i32()?).ok()?;
        let mut items = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            items.push(self.payload(inner, depth + 1, key)?);
        }
        Some((inner, items))
    }
}

/// Paletted container by its cells: runs of palette-entry hashes, so a
/// repacked palette (another order or bit width) hashes the same.
fn cells_hash(palette: &[u64], data: Option<&[u8]>, cells: usize, min_bits: u32) -> Option<u64> {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    let mut run = |entry: u64, len: usize| {
        h.write_u64(entry);
        h.write_usize(len);
    };
    match (palette.len(), data) {
        (0, _) => return None,
        (1, _) => run(palette[0], cells),
        (len, Some(data)) => {
            let bits = (u32::BITS - (len as u32 - 1).leading_zeros()).max(min_bits) as usize;
            let per = 64 / bits;
            if data.len() / 8 != cells.div_ceil(per) {
                return None;
            }
            let mask = (1u64 << bits) - 1;
            let (mut current, mut count) = (u64::MAX, 0usize);
            let mut remaining = cells;
            for chunk in data.chunks_exact(8) {
                let mut word = u64::from_be_bytes(chunk.try_into().ok()?);
                let take = remaining.min(per);
                remaining -= take;
                for _ in 0..take {
                    let index = (word & mask) as usize;
                    word >>= bits;
                    let entry = *palette.get(index)?;
                    if entry == current {
                        count += 1;
                    } else {
                        if count > 0 {
                            run(current, count);
                        }
                        (current, count) = (entry, 1);
                    }
                }
            }
            run(current, count);
        }
        _ => return None,
    }
    Some(h.finish())
}

fn decompress_chunk(
    comp: u8,
    payload: &[u8],
    budget: &mut NbtBudget,
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    match comp {
        1 => {
            let dec = GzDecoder::new(payload);
            dec.take((MAX_CHUNK_NBT + 1) as u64)
                .read_to_end(out)
                .map_err(|_| "gzip decode failed")?;
        }
        2 => {
            let dec = ZlibDecoder::new(payload);
            dec.take((MAX_CHUNK_NBT + 1) as u64)
                .read_to_end(out)
                .map_err(|_| "zlib decode failed")?;
        }
        3 => {
            if payload.len() > MAX_CHUNK_NBT {
                return Err("chunk too large");
            }
            out.extend_from_slice(payload);
        }
        _ => return Err("unsupported compression"),
    }
    if out.len() > MAX_CHUNK_NBT {
        return Err("chunk too large");
    }
    budget.take(out.len())
}

struct Cursor<'a, 'b> {
    b: &'a [u8],
    off: usize,
    budget: &'b mut NbtBudget,
}

impl<'a, 'b> Cursor<'a, 'b> {
    #[inline]
    fn need(&self, n: usize) -> Result<(), &'static str> {
        if self.off.checked_add(n).is_none_or(|end| end > self.b.len()) {
            return Err("short nbt");
        }
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, &'static str> {
        self.need(1)?;
        let v = self.b[self.off];
        self.off += 1;
        Ok(v)
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, &'static str> {
        self.need(2)?;
        let v = u16::from_be_bytes([self.b[self.off], self.b[self.off + 1]]);
        self.off += 2;
        Ok(v)
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32, &'static str> {
        self.need(4)?;
        let v = i32::from_be_bytes([
            self.b[self.off],
            self.b[self.off + 1],
            self.b[self.off + 2],
            self.b[self.off + 3],
        ]);
        self.off += 4;
        Ok(v)
    }

    #[inline]
    fn read_i64(&mut self) -> Result<i64, &'static str> {
        self.need(8)?;
        let s = &self.b[self.off..self.off + 8];
        let v = i64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        self.off += 8;
        Ok(v)
    }

    fn read_string(&mut self) -> Result<String, &'static str> {
        let len = self.read_u16()? as usize;
        self.budget.take(len)?;
        self.need(len)?;
        let bytes = &self.b[self.off..self.off + len];
        let s =
            std::str::from_utf8(bytes).map_or_else(|_| decode_modified_utf8(bytes), str::to_owned);
        self.off += len;
        Ok(s)
    }

    fn read_payload(&mut self, tag: u8, depth: usize) -> Result<NbtValue, &'static str> {
        if depth > MAX_NBT_DEPTH {
            return Err("nbt depth exceeded");
        }
        match tag {
            1 => Ok(NbtValue::Byte(self.read_u8()? as i8)),
            2 => Ok(NbtValue::Short(self.read_u16()? as i16)),
            3 => Ok(NbtValue::Int(self.read_i32()?)),
            4 => Ok(NbtValue::Long(self.read_i64()?)),
            5 => {
                let bits = self.read_i32()? as u32;
                Ok(NbtValue::Float(f32::from_bits(bits)))
            }
            6 => {
                let bits = self.read_i64()? as u64;
                Ok(NbtValue::Double(f64::from_bits(bits)))
            }
            7 => {
                let n = self.read_i32()?;
                if !(0..=16_777_216).contains(&n) {
                    return Err("bad byte array");
                }
                let n = n as usize;
                self.budget.take(n)?;
                self.need(n)?;
                let out = if n == 2048 {
                    let mut arr = Box::new([0u8; 2048]);
                    arr.copy_from_slice(&self.b[self.off..self.off + 2048]);
                    NbtValue::LightArray(arr)
                } else {
                    NbtValue::Skipped
                };
                self.off += n;
                Ok(out)
            }
            8 => Ok(NbtValue::String(self.read_string()?)),
            9 => {
                let elem = self.read_u8()?;
                let n = self.read_i32()?;
                if !(0..=1_048_576).contains(&n) {
                    return Err("bad list");
                }
                let n = n as usize;
                self.budget.take(n)?;
                let mut list = Vec::with_capacity(n.min(64));
                for _ in 0..n {
                    list.push(self.read_payload(elem, depth + 1)?);
                }
                Ok(NbtValue::List(list))
            }
            10 => {
                let mut map = FxHashMap::default();
                loop {
                    let t = self.read_u8()?;
                    if t == 0 {
                        return Ok(NbtValue::Compound(map));
                    }
                    let name = self.read_string()?;
                    let val = self.read_payload(t, depth + 1)?;
                    map.insert(name, val);
                }
            }
            11 => {
                let n = self.read_i32()?;
                if !(0..=4_194_304).contains(&n) {
                    return Err("bad int array");
                }
                let bytes = (n as usize) * 4;
                self.budget.take(bytes)?;
                self.need(bytes)?;
                self.off += bytes;
                Ok(NbtValue::Skipped)
            }
            12 => {
                let n = self.read_i32()?;
                if !(0..=4_194_304).contains(&n) {
                    return Err("bad long array");
                }
                let n = n as usize;
                let bytes = n * 8;
                self.budget.take(bytes)?;
                self.need(bytes)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(self.read_i64()?);
                }
                Ok(NbtValue::LongArray(out))
            }
            _ => Err("unknown nbt tag"),
        }
    }

    fn read_str_bytes(&mut self) -> Result<&'a [u8], &'static str> {
        let len = self.read_u16()? as usize;
        self.need(len)?;
        let bytes = &self.b[self.off..self.off + len];
        self.off += len;
        Ok(bytes)
    }

    fn skip_payload(&mut self, tag: u8, depth: usize) -> Result<(), &'static str> {
        if depth > MAX_NBT_DEPTH {
            return Err("nbt depth exceeded");
        }
        match tag {
            1 => {
                self.need(1)?;
                self.off += 1;
            }
            2 => {
                self.need(2)?;
                self.off += 2;
            }
            3 | 5 => {
                self.need(4)?;
                self.off += 4;
            }
            4 | 6 => {
                self.need(8)?;
                self.off += 8;
            }
            7 => {
                let n = self.read_i32()?;
                if !(0..=16_777_216).contains(&n) {
                    return Err("bad byte array");
                }
                let n = n as usize;
                self.need(n)?;
                self.off += n;
            }
            8 => {
                let _ = self.read_str_bytes()?;
            }
            9 => {
                let elem = self.read_u8()?;
                let n = self.read_i32()?;
                if !(0..=1_048_576).contains(&n) {
                    return Err("bad list");
                }
                let n = n as usize;
                let fixed = match elem {
                    0 => Some(0),
                    1 => Some(1),
                    2 => Some(2),
                    3 | 5 => Some(4),
                    4 | 6 => Some(8),
                    _ => None,
                };
                if let Some(stride) = fixed {
                    let bytes = n.checked_mul(stride).ok_or("bad list")?;
                    self.need(bytes)?;
                    self.off += bytes;
                } else {
                    for _ in 0..n {
                        self.skip_payload(elem, depth + 1)?;
                    }
                }
            }
            10 => loop {
                let t = self.read_u8()?;
                if t == 0 {
                    break;
                }
                let _ = self.read_str_bytes()?;
                self.skip_payload(t, depth + 1)?;
            },
            11 => {
                let n = self.read_i32()?;
                if !(0..=4_194_304).contains(&n) {
                    return Err("bad int array");
                }
                let bytes = (n as usize) * 4;
                self.need(bytes)?;
                self.off += bytes;
            }
            12 => {
                let n = self.read_i32()?;
                if !(0..=4_194_304).contains(&n) {
                    return Err("bad long array");
                }
                let bytes = (n as usize) * 8;
                self.need(bytes)?;
                self.off += bytes;
            }
            _ => return Err("unknown nbt tag"),
        }
        Ok(())
    }
}

fn keep_chunk_root_key(key: &[u8]) -> bool {
    matches!(
        key,
        b"DataVersion"
            | b"xPos"
            | b"zPos"
            | b"isLightOn"
            | b"sections"
            | b"block_entities"
            | b"fabric:attachments"
            | b"Entities"
            | b"entities"
    )
}

fn parse_chunk_nbt(
    data: &[u8],
    budget: &mut NbtBudget,
) -> Result<FxHashMap<String, NbtValue>, &'static str> {
    let mut c = Cursor {
        b: data,
        off: 0,
        budget,
    };
    if c.read_u8()? != 10 {
        return Err("root not compound");
    }
    let _ = c.read_str_bytes()?;
    let mut map = FxHashMap::default();
    loop {
        let t = c.read_u8()?;
        if t == 0 {
            return Ok(map);
        }
        let key_bytes = c.read_str_bytes()?;
        if keep_chunk_root_key(key_bytes) {
            c.budget.take(key_bytes.len())?;
            let name = std::str::from_utf8(key_bytes)
                .map_or_else(|_| decode_modified_utf8(key_bytes), str::to_owned);
            let val = c.read_payload(t, 1)?;
            map.insert(name, val);
        } else {
            c.skip_payload(t, 1)?;
        }
    }
}

pub fn parse_nbt(
    data: &[u8],
    budget: &mut NbtBudget,
) -> Result<FxHashMap<String, NbtValue>, &'static str> {
    let mut c = Cursor {
        b: data,
        off: 0,
        budget,
    };
    if c.read_u8()? != 10 {
        return Err("root not compound");
    }
    let _ = c.read_string()?;
    match c.read_payload(10, 0)? {
        NbtValue::Compound(m) => Ok(m),
        _ => Err("root not compound"),
    }
}

/// Decodes Minecraft 1.16+ non-spanning packed long arrays.
pub(crate) fn decode_packed_indices(
    data: &[i64],
    palette_len: usize,
    out: &mut [u16],
) -> Result<(), &'static str> {
    let bits = (usize::BITS - (palette_len - 1).leading_zeros()).max(4) as usize;
    let per = 64 / bits;
    if data.len() != out.len().div_ceil(per) {
        return Err("wrong packed data length");
    }
    let mask = (1u64 << bits) - 1;
    let mut pos = 0usize;
    let total = out.len();
    for &raw in data {
        let mut word = raw as u64;
        let end = (pos + per).min(total);
        for dst in &mut out[pos..end] {
            let value = (word & mask) as u16;
            word >>= bits;
            if usize::from(value) >= palette_len {
                return Err("packed index is outside the palette");
            }
            *dst = value;
        }
        pos = end;
    }
    Ok(())
}

pub(crate) fn parse_region_coords(name: &str) -> Option<(i32, i32)> {
    let base = name.rsplit('/').next()?;
    let mut parts = base.split('.');
    if parts.next()? != "r" {
        return None;
    }
    let x = parts.next()?.parse().ok()?;
    let z = parts.next()?.parse().ok()?;
    // Leave space for chunk-to-block conversion, neighbors and the world bound.
    let limit = (-60_000..=60_000).contains(&x) && (-60_000..=60_000).contains(&z);
    (limit && parts.next() == Some("mca") && parts.next().is_none()).then_some((x, z))
}

#[cfg(test)]
mod content_hash_tests {
    use super::{content_hash, content_id};

    /// Root compound of named tags, in the order given.
    fn root(tags: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut out = vec![10, 0, 0];
        for (name, tagged) in tags {
            out.push(tagged[0]);
            out.extend_from_slice(&(name.len() as u16).to_be_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&tagged[1..]);
        }
        out.push(0);
        out
    }

    fn long(v: i64) -> Vec<u8> {
        let mut out = vec![4];
        out.extend_from_slice(&v.to_be_bytes());
        out
    }

    fn byte(v: u8) -> Vec<u8> {
        vec![1, v]
    }

    /// `sections`: a list of one compound `{Y: y, b: block}`, keys in `order`.
    fn sections(y: u8, block: u8, swapped: bool) -> Vec<u8> {
        let mut out = vec![9, 10, 0, 0, 0, 1];
        let entries = [(b"Y", y), (b"b", block)];
        let order: Vec<_> = if swapped {
            entries.iter().rev().collect()
        } else {
            entries.iter().collect()
        };
        for (name, v) in order {
            out.extend_from_slice(&[1, 0, 1, name[0], *v]);
        }
        out.push(0);
        out
    }

    #[test]
    fn saves_that_change_no_drawn_tag_keep_the_hash() {
        let a = root(&[
            ("LastUpdate", long(1)),
            ("InhabitedTime", long(2)),
            ("sections", sections(0, 7, false)),
            ("isLightOn", byte(1)),
        ]);
        // Another key order, new timestamps and heightmap-like extras.
        let b = root(&[
            ("isLightOn", byte(1)),
            ("Status", byte(9)),
            ("sections", sections(0, 7, true)),
            ("LastUpdate", long(900)),
        ]);
        assert_eq!(content_hash(&a), content_hash(&b));
        let c = root(&[("sections", sections(0, 8, false)), ("isLightOn", byte(1))]);
        assert_ne!(content_hash(&a), content_hash(&c));
        // Light the server computed on save is not part of the identity.
        let d = root(&[("sections", sections(0, 7, false)), ("isLightOn", byte(0))]);
        assert_eq!(content_hash(&a), content_hash(&d));
        assert_ne!(content_hash(&[1, 2, 3]), content_hash(&[1, 2, 4]));
    }

    /// Compound of named byte entries.
    fn compound(entries: &[(&str, u8)]) -> Vec<u8> {
        let mut out = vec![10];
        for (name, v) in entries {
            out.push(1);
            out.extend_from_slice(&(name.len() as u16).to_be_bytes());
            out.extend_from_slice(name.as_bytes());
            out.push(*v);
        }
        out.push(0);
        out
    }

    #[test]
    fn only_track_curve_attachments_count_and_changes_name_their_tag() {
        let with = |other: u8, curves: u8| {
            root(&[
                ("sections", sections(0, 7, false)),
                (
                    "fabric:attachments",
                    compound(&[
                        ("othermod:state", other),
                        ("blockfield:track_curves", curves),
                    ]),
                ),
            ])
        };
        let a = content_id(&with(1, 5));
        assert_eq!(a, content_id(&with(2, 5)));
        let b = content_id(&with(1, 6));
        assert_ne!(a.all, b.all);
        assert_eq!(b.differing(&a).collect::<Vec<_>>(), ["fabric:attachments"]);
        let c = content_id(&root(&[
            ("sections", sections(0, 8, false)),
            (
                "fabric:attachments",
                compound(&[("blockfield:track_curves", 5)]),
            ),
        ]));
        assert_eq!(c.differing(&a).collect::<Vec<_>>(), ["sections"]);
    }

    /// Block entity compound `{id, x, <key>: v}`.
    fn block_entity(id: &str, x: u8, key: &str, v: u8) -> Vec<u8> {
        let mut out = vec![8, 0, 2, b'i', b'd'];
        out.extend_from_slice(&(id.len() as u16).to_be_bytes());
        out.extend_from_slice(id.as_bytes());
        out.extend_from_slice(&[1, 0, 1, b'x', x]);
        out.push(1);
        out.extend_from_slice(&(key.len() as u16).to_be_bytes());
        out.extend_from_slice(key.as_bytes());
        out.push(v);
        out.push(0);
        out
    }

    fn block_entities(items: &[Vec<u8>]) -> Vec<u8> {
        let mut out = vec![9, 10];
        out.extend_from_slice(&(items.len() as i32).to_be_bytes());
        for item in items {
            out.extend_from_slice(item);
        }
        out
    }

    #[test]
    fn block_entities_count_by_drawn_state_in_any_order() {
        let id =
            |items: &[Vec<u8>]| content_id(&root(&[("block_entities", block_entities(items))]));
        let a = id(&[
            block_entity("minecraft:sign", 1, "facing", 2),
            block_entity("minecraft:beacon", 2, "Levels", 0),
            block_entity("create:copycat", 3, "Material", 4),
        ]);
        // Another order, recomputed beacon levels, a mod's own state.
        let b = id(&[
            block_entity("create:copycat", 3, "Material", 9),
            block_entity("minecraft:beacon", 2, "Levels", 4),
            block_entity("minecraft:sign", 1, "facing", 2),
        ]);
        assert_eq!(a, b);
        let c = id(&[
            block_entity("minecraft:sign", 1, "facing", 3),
            block_entity("minecraft:beacon", 2, "Levels", 0),
            block_entity("create:copycat", 3, "Material", 4),
        ]);
        assert_eq!(c.differing(&a).collect::<Vec<_>>(), ["block_entities"]);
        // An empty list, whatever its element type, is no list.
        let sections_only = root(&[("sections", sections(0, 7, false))]);
        let empty_end = root(&[
            ("sections", sections(0, 7, false)),
            ("block_entities", vec![9, 0, 0, 0, 0, 0]),
        ]);
        let empty_compound = root(&[
            ("block_entities", vec![9, 10, 0, 0, 0, 0]),
            ("sections", sections(0, 7, false)),
        ]);
        assert_eq!(content_id(&sections_only), content_id(&empty_end));
        assert_eq!(content_id(&sections_only), content_id(&empty_compound));
        let no_entities = root(&[("Entities", vec![9, 0, 0, 0, 0, 0])]);
        assert_eq!(content_id(&no_entities).all, super::EMPTY_CONTENT);
        // A modded sign is drawn.
        let d = id(&[block_entity("othermod:sign", 1, "facing", 2)]);
        let e = id(&[block_entity("othermod:sign", 1, "facing", 3)]);
        assert_ne!(d, e);
    }

    /// `block_states` with a string palette and 4-bit packed `data`, the
    /// first `n` cells pointing at `cells[i]`.
    fn block_states(palette: &[&str], cells: &[u8], bits: usize) -> Vec<u8> {
        let mut out = vec![10];
        out.extend_from_slice(&[9, 0, 7]);
        out.extend_from_slice(b"palette");
        out.push(8);
        out.extend_from_slice(&(palette.len() as i32).to_be_bytes());
        for p in palette {
            out.extend_from_slice(&(p.len() as u16).to_be_bytes());
            out.extend_from_slice(p.as_bytes());
        }
        let per = 64 / bits;
        let mut words = vec![0u64; 4096usize.div_ceil(per)];
        for i in 0..4096 {
            let v = u64::from(cells[i % cells.len()]);
            words[i / per] |= v << ((i % per) * bits);
        }
        out.extend_from_slice(&[12, 0, 4]);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(words.len() as i32).to_be_bytes());
        for w in words {
            out.extend_from_slice(&w.to_be_bytes());
        }
        out.push(0);
        out
    }

    #[test]
    fn repacked_palettes_and_light_keep_the_hash() {
        let wrap = |states: Vec<u8>, light: u8| {
            let mut section = vec![9, 10, 0, 0, 0, 1];
            section.push(10);
            section.extend_from_slice(&[0, 12]);
            section.extend_from_slice(b"block_states");
            section.extend_from_slice(&states[1..]);
            section.extend_from_slice(&[7, 0, 8]);
            section.extend_from_slice(b"SkyLight");
            section.extend_from_slice(&2048i32.to_be_bytes());
            section.extend_from_slice(&[light; 2048]);
            section.push(0);
            root(&[("sections", section)])
        };
        // Stone, air, stone, ... saved with palette [air, stone], then
        // repacked by first use as [stone, air] with new light; a palette
        // over 16 entries packs 5 bits per cell.
        let a = wrap(block_states(&["air", "stone"], &[1, 0], 4), 0);
        let b = wrap(block_states(&["stone", "air", "unused"], &[0, 1], 4), 15);
        assert_eq!(content_hash(&a), content_hash(&b));
        let wide: Vec<String> = (0..17).map(|i| format!("x{i}")).collect();
        let mut names: Vec<&str> = vec!["air", "stone"];
        names.extend(wide.iter().map(String::as_str));
        let b = wrap(block_states(&names, &[1, 0], 5), 15);
        assert_eq!(content_hash(&a), content_hash(&b));
        let c = wrap(block_states(&["air", "stone"], &[1, 1, 0], 4), 0);
        assert_ne!(content_hash(&a), content_hash(&c));
    }
}
