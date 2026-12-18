//! Size-capped Minecraft Anvil (.mca) and NBT parser.

use std::io::Read;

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

pub(crate) fn parse_region(
    data: &[u8],
    coords: (i32, i32),
    budget: &mut NbtBudget,
    external: impl FnMut(i32, i32) -> Result<Vec<u8>, String>,
    ingest: impl FnMut(i32, i32, u64, Result<FxHashMap<String, NbtValue>, String>) -> bool,
) {
    parse_region_filtered(data, coords, budget, external, |_, _, _| true, ingest);
}

/// [`parse_region`] that decodes only chunks `want` accepts by position and
/// stored-bytes hash; unreadable slots reach `want` with hash 0.
pub(crate) fn parse_region_filtered(
    data: &[u8],
    (rx, rz): (i32, i32),
    budget: &mut NbtBudget,
    mut external: impl FnMut(i32, i32) -> Result<Vec<u8>, String>,
    mut want: impl FnMut(i32, i32, u64) -> bool,
    mut ingest: impl FnMut(i32, i32, u64, Result<FxHashMap<String, NbtValue>, String>) -> bool,
) {
    let mut decomp_buf = Vec::with_capacity(65536);
    for (i, entry) in data[..4096].as_chunks::<4>().0.iter().enumerate() {
        let offset = u32::from_be_bytes([0, entry[0], entry[1], entry[2]]) as usize;
        let sectors = usize::from(entry[3]);
        if offset == 0 && sectors == 0 {
            continue;
        }
        let cx = rx * 32 + (i % 32) as i32;
        let cz = rz * 32 + (i / 32) as i32;
        let mut content = 0u64;
        let root = (|| {
            let start = offset * 4096;
            if offset < 2 || sectors == 0 {
                return Err("invalid region sector location".to_owned());
            }
            let len_bytes = data.get(start..start + 4).ok_or("missing chunk length")?;
            let length = u32::from_be_bytes(len_bytes.try_into().unwrap()) as usize;
            if length == 0 || length > sectors * 4096 - 4 {
                return Err("invalid chunk length".to_owned());
            }
            let chunk = data
                .get(start + 4..start + 4 + length)
                .ok_or("truncated chunk payload")?;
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
            decomp_buf.clear();
            decompress_chunk(compression & 0x7f, payload, budget, &mut decomp_buf)
                .map_err(|reason| format!("{reason} (compression {})", compression & 0x7f))?;
            content = content_hash(&decomp_buf);
            if !want(cx, cz, content) {
                return Err(String::new());
            }
            let root = parse_nbt(&decomp_buf, budget)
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
        if matches!(&root, Err(e) if e.is_empty()) {
            continue;
        }
        if !ingest(cx, cz, content, root) || budget.left == 0 {
            break;
        }
    }
}

/// Identity of a stored chunk's content: equal NBT gives equal hashes, so a
/// reloaded package keeps the meshes and parsed data of its unchanged
/// chunks. The server rewrites every loaded chunk's `LastUpdate` and
/// `InhabitedTime` on save; those values are left out, or one edit would
/// look like a change to every chunk near a player.
pub(crate) fn content_hash(nbt: &[u8]) -> u64 {
    use std::hash::Hasher;
    let mut skip: [Option<usize>; 2] = [None; 2];
    for (slot, name) in skip.iter_mut().zip([&b"LastUpdate"[..], b"InhabitedTime"]) {
        let mut tag = vec![4u8, 0, name.len() as u8];
        tag.extend_from_slice(name);
        *slot = nbt
            .windows(tag.len())
            .position(|w| w == tag.as_slice())
            .map(|at| at + tag.len())
            .filter(|&at| at + 8 <= nbt.len());
    }
    let mut h = rustc_hash::FxHasher::default();
    h.write_usize(nbt.len());
    let mut from = 0;
    let mut cuts: Vec<usize> = skip.iter().flatten().copied().collect();
    cuts.sort_unstable();
    for at in cuts {
        if at >= from {
            h.write(&nbt[from..at]);
            from = at + 8;
        }
    }
    h.write(&nbt[from.min(nbt.len())..]);
    // Never 0: 0 marks a chunk without stored terrain.
    h.finish() | 1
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
    for (i, index) in out.iter_mut().enumerate() {
        let value = ((data[i / per] as u64 >> ((i % per) * bits)) & mask) as u16;
        if usize::from(value) >= palette_len {
            return Err("packed index is outside the palette");
        }
        *index = value;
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
    use super::content_hash;

    fn chunk(last_update: i64, inhabited: i64, block: u8) -> Vec<u8> {
        let mut out = vec![10, 0, 0];
        for (name, v) in [("LastUpdate", last_update), ("InhabitedTime", inhabited)] {
            out.extend_from_slice(&[4, 0, name.len() as u8]);
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&v.to_be_bytes());
        }
        out.extend_from_slice(&[1, 0, 1, b'b', block, 0]);
        out
    }

    #[test]
    fn save_timestamps_do_not_change_the_hash() {
        assert_eq!(
            content_hash(&chunk(1, 2, 7)),
            content_hash(&chunk(900, 4000, 7))
        );
        assert_ne!(content_hash(&chunk(1, 2, 7)), content_hash(&chunk(1, 2, 8)));
    }
}
