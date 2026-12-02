//! Size-capped Minecraft Anvil (.mca) and NBT parser.

use std::io::Read;

use flate2::read::{GzDecoder, ZlibDecoder};
use rustc_hash::FxHashMap;

pub const MAX_REGION_BYTES: usize = 32 << 20;
pub const MAX_CHUNK_NBT: usize = 8 << 20;
pub const MAX_SCENE_NBT: usize = 256 << 20;
const MAX_NBT_DEPTH: usize = 64;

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

pub fn parse_region<F>(data: &[u8], rx: i32, rz: i32, budget: &mut NbtBudget, mut ingest: F)
where
    F: FnMut(i32, i32, FxHashMap<String, NbtValue>) -> bool,
{
    if data.len() < 8192 {
        return;
    }
    let mut decomp_buf = Vec::with_capacity(65536);
    for i in 0..1024usize {
        let off = ((data[i * 4] as usize) << 16)
            | ((data[i * 4 + 1] as usize) << 8)
            | (data[i * 4 + 2] as usize);
        let sectors = data[i * 4 + 3];
        if off == 0 || sectors == 0 {
            continue;
        }
        let start = off * 4096;
        if start + 5 > data.len() {
            continue;
        }
        let length = u32::from_be_bytes([
            data[start],
            data[start + 1],
            data[start + 2],
            data[start + 3],
        ]) as usize;
        if length < 5 || start + 4 + length > data.len() || length > MAX_CHUNK_NBT + 8 {
            continue;
        }
        let comp = data[start + 4];
        if (comp & 128) != 0 {
            continue;
        }
        let payload = &data[start + 5..start + 4 + length];
        decomp_buf.clear();
        if decompress_chunk(comp, payload, budget, &mut decomp_buf).is_err() {
            continue;
        }
        let Ok(root) = parse_nbt(&decomp_buf, budget) else {
            continue;
        };
        let mut cx = rx * 32 + (i % 32) as i32;
        let mut cz = rz * 32 + (i / 32) as i32;
        if let Some(v) = root.get("xPos").and_then(NbtValue::as_i32) {
            cx = v;
        }
        if let Some(v) = root.get("zPos").and_then(NbtValue::as_i32) {
            cz = v;
        }
        if !ingest(cx, cz, root) {
            return;
        }
    }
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
        let s = String::from_utf8_lossy(&self.b[self.off..self.off + len]).into_owned();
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

/// Decodes Minecraft 1.16+ non-spanning packed long arrays into `count` palette indices.
pub fn decode_packed_indices(data: &[i64], palette_len: usize, count: usize, out: &mut [u16]) {
    let mut bits = 4usize;
    while (1usize << bits) < palette_len {
        bits += 1;
    }
    let per = 64 / bits;
    let mask = (1u64 << bits) - 1;
    let mut idx = 0usize;
    for &w in data {
        let u = w as u64;
        for k in 0..per {
            if idx >= count {
                return;
            }
            out[idx] = ((u >> (k * bits)) & mask) as u16;
            idx += 1;
        }
    }
    while idx < count {
        out[idx] = 0;
        idx += 1;
    }
}

pub fn parse_region_coords(name: &str) -> (i32, i32) {
    let base = name.rsplit('/').next().unwrap_or(name);
    let mut parts = base.split('.');
    let _r = parts.next();
    let x = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let z = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    (x, z)
}
