//! Minecraft Anvil world loader, compact section storage, block_display entities,
//! 15-level SkyLight & BlockLight BFS solver, and bounded LRU scene cache.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use rustc_hash::{FxHashMap, FxHashSet};
use zip::ZipArchive;

use crate::assets::{
    AssetPack, BakedElement, BakedFace, BakedModel, FACE_DOWN, FACE_EAST, FACE_NORTH, FACE_SOUTH,
    FACE_UP, FACE_WEST, SignGeometry, TexImage, Texel, block_light_level, is_air_or_invisible,
    is_leaves_name, short_block_name,
};
use crate::math::{Aabb, Affine3x4, Mat3, floor_div16};
use crate::nbt::{
    MAX_EXTERNAL_BYTES, MAX_REGION_BYTES, MAX_REGION_NBT, NbtBudget, NbtValue,
    decode_packed_indices, parse_region, parse_region_coords,
};
use crate::text::{self, FONT_SCALE};
use crate::{block_entity, decor::Decoration};

const MAX_SCENE_CHUNKS: usize = 16_384;
const MAX_CACHE_WORLDS: usize = 4;

#[derive(Debug, Clone)]
pub struct BlockDef {
    pub name: String,
    pub model: Option<Arc<BakedModel>>,
    pub fallback_color: Texel,
    pub opaque: bool,
    pub transparent: bool,
    pub is_water: bool,
    pub cull_same_neighbor: bool,
    pub light_level: u8,
    sign: Option<SignGeometry>,
    block_entity_props: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Clone)]
pub struct DisplayEntity {
    pub bounds: Aabb,
    pub inv_mat: Affine3x4,
    pub fwd_rot: Mat3,
    pub model: Option<Arc<BakedModel>>,
    pub fallback_color: Texel,
    pub brightness_override: Option<(u8, u8)>, // (sky, block) when NBT specifies `brightness`
    pub billboard: u8,                         // 0 fixed, 1 vertical, 2 horizontal, 3 center
    pub anchor: [f64; 3],
    pub yaw: f64,
    pub pitch: f64,
    pub tail: Affine3x4, // entity `transformation` + display/context + centering
    pub see_through: bool,
}

#[derive(Debug)]
pub struct SectionData {
    pub uniform: u16,
    pub blocks: Option<Box<[u16; 4096]>>,
    pub sky_light: Option<Box<[u8; 2048]>>,
    pub block_light: Option<Box<[u8; 2048]>>,
}

impl SectionData {
    #[inline]
    pub fn block_at(&self, lx: usize, ly: usize, lz: usize) -> u16 {
        match &self.blocks {
            Some(arr) => arr[(ly << 8) | (lz << 4) | lx],
            None => self.uniform,
        }
    }

    #[inline]
    pub fn sky_at(&self, idx: usize) -> u8 {
        match &self.sky_light {
            Some(arr) => (arr[idx >> 1] >> ((idx & 1) * 4)) & 0x0f,
            None => 0,
        }
    }

    #[inline]
    pub fn set_sky_at(&mut self, idx: usize, lvl: u8) {
        let arr = self.sky_light.get_or_insert_with(|| Box::new([0u8; 2048]));
        let shift = (idx & 1) * 4;
        arr[idx >> 1] = (arr[idx >> 1] & !(0x0f << shift)) | ((lvl & 0x0f) << shift);
    }

    #[inline]
    pub fn block_light_at(&self, idx: usize) -> u8 {
        match &self.block_light {
            Some(arr) => (arr[idx >> 1] >> ((idx & 1) * 4)) & 0x0f,
            None => 0,
        }
    }

    #[inline]
    pub fn set_block_light_at(&mut self, idx: usize, lvl: u8) {
        let arr = self
            .block_light
            .get_or_insert_with(|| Box::new([0u8; 2048]));
        let shift = (idx & 1) * 4;
        arr[idx >> 1] = (arr[idx >> 1] & !(0x0f << shift)) | ((lvl & 0x0f) << shift);
    }
}

#[derive(Debug, Default)]
pub struct ChunkData {
    pub sections: FxHashMap<i32, SectionData>,
    pub lights: Vec<(i32, i32, i32, u8)>,
    pub displays: Vec<DisplayEntity>,
    pub(crate) replaced_blocks: FxHashSet<(i32, i32, i32)>,
    pub max_section_y: i32,
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EntityWarnings {
    pub skipped_entities: usize,
    pub missing_painting_textures: usize,
}

impl EntityWarnings {
    pub fn is_empty(&self) -> bool {
        self.skipped_entities == 0 && self.missing_painting_textures == 0
    }
}

pub struct WorldScene {
    pub entity_warnings: EntityWarnings,
    pub defs: Vec<BlockDef>,
    def_index: FxHashMap<String, u16>,
    pub chunks: FxHashMap<(i32, i32), ChunkData>,
    pub has_light: bool,
    pub min_x: i32,
    pub max_x: i32,
    pub min_y: i32,
    pub max_y: i32,
    pub min_z: i32,
    pub max_z: i32,
    pub has_data: bool,
    pub warnings: Vec<String>,
    pub overlays: Vec<DisplayEntity>, // see-through text displays, composited over everything
}

impl WorldScene {
    fn new() -> Self {
        Self {
            entity_warnings: EntityWarnings::default(),
            defs: vec![BlockDef {
                name: "air".to_owned(),
                model: None,
                fallback_color: Texel::default(),
                opaque: false,
                transparent: true,
                is_water: false,
                cull_same_neighbor: false,
                light_level: 0,
                sign: None,
                block_entity_props: None,
            }],
            def_index: FxHashMap::default(),
            chunks: FxHashMap::default(),
            has_light: false,
            min_x: 0,
            max_x: 0,
            min_y: 0,
            max_y: 0,
            min_z: 0,
            max_z: 0,
            has_data: false,
            warnings: Vec::new(),
            overlays: Vec::new(),
        }
    }

    fn warn(&mut self, message: String) {
        const MAX_WARNINGS: usize = 64;
        if self.warnings.len() < MAX_WARNINGS {
            self.warnings.push(message);
        } else if self.warnings.len() == MAX_WARNINGS {
            self.warnings
                .push("additional world warnings omitted".to_owned());
        }
    }

    fn intern_def(
        &mut self,
        full_name: &str,
        props: &BTreeMap<String, String>,
        assets: Option<&AssetPack>,
    ) -> u16 {
        let short = short_block_name(full_name);
        if is_air_or_invisible(short) {
            return 0;
        }
        let key = canonical_block_key(full_name, props);
        if let Some(&id) = self.def_index.get(&key) {
            return id;
        }
        if self.defs.len() >= 65_535 {
            self.warn("scene block definition limit exceeded".to_owned());
            return 0;
        }
        let model = assets.and_then(|ap| ap.resolve_model(full_name, props, &key));
        let light_level = model
            .as_ref()
            .map(|m| m.light_level)
            .unwrap_or_else(|| block_light_level(short, props));
        let (opaque, transparent, is_water, cull_same_neighbor) = match &model {
            Some(m) => (
                m.full_opaque,
                m.transparent,
                m.is_water,
                m.cull_same_neighbor,
            ),
            None => {
                let w = short == "water";
                let g = short.contains("glass") || short == "ice";
                let t = w || is_leaves_name(short) || g;
                (!t, t, w, w || g)
            }
        };
        let id = self.defs.len() as u16;
        self.defs.push(BlockDef {
            name: short.to_owned(),
            model,
            fallback_color: fallback_color_for(short),
            opaque,
            transparent,
            is_water,
            cull_same_neighbor,
            light_level,
            sign: SignGeometry::from_state(short, props),
            block_entity_props: (crate::assets::split_ns(full_name).0 == "minecraft"
                && block_entity::kind(short).is_some())
            .then(|| props.clone()),
        });
        self.def_index.insert(key, id);
        id
    }

    #[inline]
    pub fn block_id_at(&self, x: i32, y: i32, z: i32) -> u16 {
        let cx = floor_div16(x);
        let cz = floor_div16(z);
        let Some(ch) = self.chunks.get(&(cx, cz)) else {
            return 0;
        };
        let cy = floor_div16(y);
        let Some(sec) = ch.sections.get(&cy) else {
            return 0;
        };
        let lx = (x - cx * 16) as usize;
        let ly = (y - cy * 16) as usize;
        let lz = (z - cz * 16) as usize;
        sec.block_at(lx, ly, lz)
    }

    #[inline]
    pub fn is_opaque(&self, x: i32, y: i32, z: i32) -> bool {
        self.defs[self.block_id_at(x, y, z) as usize].opaque
            && !self
                .chunks
                .get(&(floor_div16(x), floor_div16(z)))
                .is_some_and(|ch| ch.replaced_blocks.contains(&(x, y, z)))
    }

    /// Reads 4-bit `(sky, block)` light levels `[0..15]` at `(x, y, z)`.
    #[inline]
    pub fn light_at(&self, x: i32, y: i32, z: i32) -> (u8, u8, bool) {
        if y > self.max_y {
            return (15, 0, true);
        }
        let cx = floor_div16(x);
        let cz = floor_div16(z);
        let Some(ch) = self.chunks.get(&(cx, cz)) else {
            return (15, 0, true);
        };
        let cy = floor_div16(y);
        let Some(sec) = ch.sections.get(&cy) else {
            return if cy > ch.max_section_y {
                (15, 0, true)
            } else {
                (0, 0, true)
            };
        };
        if sec.sky_light.is_none() && sec.block_light.is_none() {
            return (0, 0, false);
        }
        let lx = (x - cx * 16) as usize;
        let ly = (y - cy * 16) as usize;
        let lz = (z - cz * 16) as usize;
        let idx = (ly << 8) | (lz << 4) | lx;
        (sec.sky_at(idx), sec.block_light_at(idx), true)
    }

    fn update_bounds(&mut self, cx: i32, sy: i32, cz: i32) {
        let (x0, x1) = (cx * 16, cx * 16 + 15);
        let (y0, y1) = (sy * 16, sy * 16 + 15);
        let (z0, z1) = (cz * 16, cz * 16 + 15);
        if !self.has_data {
            self.min_x = x0;
            self.max_x = x1;
            self.min_y = y0;
            self.max_y = y1;
            self.min_z = z0;
            self.max_z = z1;
            self.has_data = true;
            return;
        }
        self.min_x = self.min_x.min(x0);
        self.max_x = self.max_x.max(x1);
        self.min_y = self.min_y.min(y0);
        self.max_y = self.max_y.max(y1);
        self.min_z = self.min_z.min(z0);
        self.max_z = self.max_z.max(z1);
    }

    /// Runs Minecraft's 15-level 3D SkyLight & BlockLight BFS propagation when a map
    /// package omits precomputed Anvil light nibble arrays.
    fn compute_lighting(&mut self) {
        let mut chunk_max_opaque: FxHashMap<(i32, i32), i32> =
            FxHashMap::with_capacity_and_hasher(self.chunks.len(), Default::default());

        // Pass 1: Vertical sky columns (15 in open sky, -1 per leaf/water, 0 below opaque).
        for (&ck, ch) in &mut self.chunks {
            if ch.sections.is_empty() {
                continue;
            }
            let min_sy = *ch.sections.keys().min().unwrap_or(&0);
            let max_sy = *ch.sections.keys().max().unwrap_or(&0);
            ch.max_section_y = max_sy;
            let top_y = (max_sy + 1) * 16 - 1;
            let bot_y = min_sy * 16;
            let mut max_op = bot_y - 1;

            for lz in 0..16usize {
                for lx in 0..16usize {
                    let mut sky = 15u8;
                    for y in (bot_y..=top_y).rev() {
                        let cy = floor_div16(y);
                        let ly = (y - cy * 16) as usize;
                        let Some(sec) = ch.sections.get_mut(&cy) else {
                            continue;
                        };
                        let id = sec.block_at(lx, ly, lz);
                        if id != 0 {
                            let def = &self.defs[id as usize];
                            if def.opaque {
                                if y > max_op {
                                    max_op = y;
                                }
                                break;
                            }
                            if def.is_water || is_leaves_name(&def.name) {
                                sky = sky.saturating_sub(1);
                            }
                        }
                        if sky > 0 {
                            let idx = (ly << 8) | (lz << 4) | lx;
                            sec.set_sky_at(idx, sky);
                        }
                    }
                }
            }
            chunk_max_opaque.insert(ck, max_op);
        }

        const DIRS: [(i32, i32, i32); 6] = [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ];

        // Seed SkyLight BFS only in the vertical band near opaque blocks.
        let mut sky_q: VecDeque<(i32, i32, i32, u8)> = VecDeque::with_capacity(65_536);
        for (&ck, ch) in &self.chunks {
            let mut band_top = chunk_max_opaque.get(&ck).copied().unwrap_or(self.min_y - 1);
            for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                if let Some(&nt) = chunk_max_opaque.get(&(ck.0 + dx, ck.1 + dz)) {
                    band_top = band_top.max(nt);
                }
            }
            let (bx, bz) = (ck.0 * 16, ck.1 * 16);
            for (&sy, sec) in &ch.sections {
                if sec.sky_light.is_none() {
                    continue;
                }
                let by = sy * 16;
                if by > band_top {
                    continue;
                }
                let ly_max = (band_top - by).min(15) as usize;
                for ly in 0..=ly_max {
                    let wy = by + ly as i32;
                    for lz in 0..16usize {
                        let wz = bz + lz as i32;
                        for lx in 0..16usize {
                            let idx = (ly << 8) | (lz << 4) | lx;
                            let lvl = sec.sky_at(idx);
                            if lvl <= 1 {
                                continue;
                            }
                            let wx = bx + lx as i32;
                            if lx > 0 && lx < 15 && lz > 0 && lz < 15 && ly > 0 && ly < 15 {
                                let mut need = false;
                                for (dx, dy, dz) in DIRS {
                                    let nlx = (lx as i32 + dx) as usize;
                                    let nly = (ly as i32 + dy) as usize;
                                    let nlz = (lz as i32 + dz) as usize;
                                    let nid = sec.block_at(nlx, nly, nlz);
                                    if !self.defs[nid as usize].opaque {
                                        let nidx = (nly << 8) | (nlz << 4) | nlx;
                                        if sec.sky_at(nidx) + 1 < lvl {
                                            need = true;
                                            break;
                                        }
                                    }
                                }
                                if need {
                                    sky_q.push_back((wx, wy, wz, lvl));
                                }
                                continue;
                            }
                            for (dx, dy, dz) in DIRS {
                                let (nx, ny, nz) = (wx + dx, wy + dy, wz + dz);
                                if ny < self.min_y || ny > self.max_y {
                                    continue;
                                }
                                if !self.is_opaque(nx, ny, nz)
                                    && self.raw_sky_light(nx, ny, nz) + 1 < lvl
                                {
                                    sky_q.push_back((wx, wy, wz, lvl));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        while let Some((x, y, z, lvl)) = sky_q.pop_front() {
            if lvl <= 1 {
                continue;
            }
            let next_lvl = lvl - 1;
            for (dx, dy, dz) in DIRS {
                let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                if ny < self.min_y || ny > self.max_y {
                    continue;
                }
                let cx = floor_div16(nx);
                let cz = floor_div16(nz);
                let Some(ch) = self.chunks.get_mut(&(cx, cz)) else {
                    continue;
                };
                let cy = floor_div16(ny);
                let sec = ch.sections.entry(cy).or_insert_with(|| SectionData {
                    uniform: 0,
                    blocks: None,
                    sky_light: None,
                    block_light: None,
                });
                let lx = (nx - cx * 16) as usize;
                let ly = (ny - cy * 16) as usize;
                let lz = (nz - cz * 16) as usize;
                let nid = sec.block_at(lx, ly, lz);
                if self.defs[nid as usize].opaque {
                    continue;
                }
                let idx = (ly << 8) | (lz << 4) | lx;
                if sec.sky_at(idx) < next_lvl {
                    sec.set_sky_at(idx, next_lvl);
                    if next_lvl > 1 {
                        sky_q.push_back((nx, ny, nz, next_lvl));
                    }
                }
            }
        }

        // Pass 2: BlockLight BFS from every emissive block and invisible minecraft:light source.
        let mut blk_q: VecDeque<(i32, i32, i32, u8)> = VecDeque::with_capacity(8192);
        let seeds: Vec<(i32, i32, i32, u8)> = self
            .chunks
            .values()
            .flat_map(|ch| ch.lights.iter().copied())
            .collect();
        for (x, y, z, lvl) in seeds {
            let lvl = lvl.clamp(1, 15);
            let cx = floor_div16(x);
            let cz = floor_div16(z);
            if let Some(ch) = self.chunks.get_mut(&(cx, cz)) {
                let cy = floor_div16(y);
                let sec = ch.sections.entry(cy).or_insert_with(|| SectionData {
                    uniform: 0,
                    blocks: None,
                    sky_light: None,
                    block_light: None,
                });
                let idx = (((y - cy * 16) as usize) << 8)
                    | (((z - cz * 16) as usize) << 4)
                    | ((x - cx * 16) as usize);
                if sec.block_light_at(idx) < lvl {
                    sec.set_block_light_at(idx, lvl);
                    blk_q.push_back((x, y, z, lvl));
                }
            }
        }

        while let Some((x, y, z, lvl)) = blk_q.pop_front() {
            if lvl <= 1 {
                continue;
            }
            let next_lvl = lvl - 1;
            for (dx, dy, dz) in DIRS {
                let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                if ny < self.min_y || ny > self.max_y {
                    continue;
                }
                let cx = floor_div16(nx);
                let cz = floor_div16(nz);
                let Some(ch) = self.chunks.get_mut(&(cx, cz)) else {
                    continue;
                };
                let cy = floor_div16(ny);
                let sec = ch.sections.entry(cy).or_insert_with(|| SectionData {
                    uniform: 0,
                    blocks: None,
                    sky_light: None,
                    block_light: None,
                });
                let lx = (nx - cx * 16) as usize;
                let ly = (ny - cy * 16) as usize;
                let lz = (nz - cz * 16) as usize;
                let nid = sec.block_at(lx, ly, lz);
                if self.defs[nid as usize].opaque {
                    continue;
                }
                let idx = (ly << 8) | (lz << 4) | lx;
                if sec.block_light_at(idx) < next_lvl {
                    sec.set_block_light_at(idx, next_lvl);
                    if next_lvl > 1 {
                        blk_q.push_back((nx, ny, nz, next_lvl));
                    }
                }
            }
        }
        self.has_light = true;
    }

    #[inline]
    fn raw_sky_light(&self, x: i32, y: i32, z: i32) -> u8 {
        let cx = floor_div16(x);
        let cz = floor_div16(z);
        let Some(ch) = self.chunks.get(&(cx, cz)) else {
            return 0;
        };
        let cy = floor_div16(y);
        let Some(sec) = ch.sections.get(&cy) else {
            return 0;
        };
        let idx = (((y - cy * 16) as usize) << 8)
            | (((z - cz * 16) as usize) << 4)
            | ((x - cx * 16) as usize);
        sec.sky_at(idx)
    }
}

/// Loads an Anvil world from either a map package `.zip` or an extracted directory.
pub fn load_world(path: &Path, assets: Option<&AssetPack>) -> Result<WorldScene, String> {
    if path.is_dir() {
        load_world_dir(path, assets)
    } else {
        load_world_zip(path, assets)
    }
}

fn load_world_zip(zip_path: &Path, assets: Option<&AssetPack>) -> Result<WorldScene, String> {
    let file =
        File::open(zip_path).map_err(|e| format!("open package {}: {e}", zip_path.display()))?;
    let mut archive = ZipArchive::new(file).map_err(|e| format!("invalid package zip: {e}"))?;

    let mut entries: Vec<(String, usize)> = Vec::new();
    for i in 0..archive.len() {
        if let Some(name) = archive.name_for_index(i)
            && name.ends_with(".mca")
            && (is_region_path(name) || is_entity_path(name))
        {
            entries.push((name.to_owned(), i));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut loader = AnvilLoader::new(assets);
    for (name, idx) in entries {
        let raw = archive
            .by_index(idx)
            .map_err(|err| err.to_string())
            .and_then(|file| read_limited(file, MAX_REGION_BYTES));
        let (prefix, _) = name.rsplit_once('/').expect("region path has a directory");
        let external = |cx, cz| {
            let path = format!("{prefix}/c.{cx}.{cz}.mcc");
            archive
                .by_name(&path)
                .map_err(|err| format!("{path}: {err}"))
                .and_then(|file| {
                    read_limited(file, MAX_EXTERNAL_BYTES).map_err(|err| format!("{path}: {err}"))
                })
        };
        loader.region(&name, is_region_path(&name), raw, external);
    }

    loader.finish()
}

fn load_world_dir(dir: &Path, assets: Option<&AssetPack>) -> Result<WorldScene, String> {
    let mut loader = AnvilLoader::new(assets);
    for (name, is_region) in [
        ("world/region", true),
        ("region", true),
        ("world/entities", false),
        ("entities", false),
    ] {
        let sub = dir.join(name);
        let entries = match std::fs::read_dir(&sub) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => {
                loader
                    .scene
                    .warn(format!("{name}: cannot read directory: {err}"));
                continue;
            }
        };
        let mut files = Vec::new();
        for entry in entries {
            match entry {
                Ok(entry) if entry.path().extension().is_some_and(|e| e == "mca") => {
                    files.push(entry.path())
                }
                Ok(_) => {}
                Err(err) => loader
                    .scene
                    .warn(format!("{name}: cannot list region: {err}")),
            }
        }
        files.sort();
        for path in files {
            let raw = read_file_limited(&path, MAX_REGION_BYTES);
            let external = |cx, cz| {
                read_file_limited(&sub.join(format!("c.{cx}.{cz}.mcc")), MAX_EXTERNAL_BYTES)
            };
            let name = path.strip_prefix(dir).unwrap_or(&path).to_string_lossy();
            loader.region(&name, is_region, raw, external);
        }
    }

    loader.finish()
}

fn read_limited(reader: impl Read, limit: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    reader
        .take((limit + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|err| err.to_string())?;
    if bytes.len() > limit {
        return Err(format!("file exceeds {limit} bytes"));
    }
    Ok(bytes)
}

fn read_file_limited(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    File::open(path)
        .map_err(|err| err.to_string())
        .and_then(|file| read_limited(file, limit))
        .map_err(|err| format!("{}: {err}", path.display()))
}

struct AnvilLoader<'a> {
    assets: Option<&'a AssetPack>,
    scene: WorldScene,
    chunks_read: usize,
}

impl<'a> AnvilLoader<'a> {
    fn new(assets: Option<&'a AssetPack>) -> Self {
        Self {
            assets,
            scene: WorldScene::new(),
            chunks_read: 0,
        }
    }

    fn region(
        &mut self,
        name: &str,
        is_region: bool,
        raw: Result<Vec<u8>, String>,
        external: impl FnMut(i32, i32) -> Result<Vec<u8>, String>,
    ) {
        let raw = match raw {
            // Minecraft leaves 0-byte region files where nothing was saved.
            Ok(raw) if raw.is_empty() => return,
            Ok(raw) if raw.len() >= 8192 => raw,
            Ok(_) => {
                self.scene.warn(format!("{name}: truncated region header"));
                return;
            }
            Err(err) => {
                self.scene
                    .warn(format!("{name}: cannot read region: {err}"));
                return;
            }
        };
        let Some(coords) = parse_region_coords(name) else {
            self.scene
                .warn(format!("{name}: invalid region coordinates"));
            return;
        };
        let mut budget = NbtBudget::new(MAX_REGION_NBT);
        parse_region(&raw, coords, &mut budget, external, |cx, cz, root| {
            let mut root = match root {
                Ok(root) => root,
                Err(err) => {
                    self.scene
                        .warn(format!("{name}, chunk ({cx}, {cz}): {err}"));
                    return true;
                }
            };
            // Modern root-level sections start in 1.18. The renderer is tested through 1.21.1.
            if let Some(version) = root.get("DataVersion")
                && !version
                    .as_i32()
                    .is_some_and(|id| (2860..=3955).contains(&id))
            {
                let version = version
                    .as_i32()
                    .map_or_else(|| "invalid".to_owned(), |v| v.to_string());
                self.scene.warn(format!(
                    "{name}, chunk ({cx}, {cz}): unknown DataVersion {version}"
                ));
            }
            if is_region {
                if self.chunks_read >= MAX_SCENE_CHUNKS {
                    self.scene.warn(format!(
                        "{name}, chunk ({cx}, {cz}): scene chunk limit exceeded"
                    ));
                    return false;
                }
                if ingest_region_chunk(&mut self.scene, cx, cz, &mut root, self.assets) {
                    self.chunks_read += 1;
                }
            } else if root
                .get("Entities")
                .or_else(|| root.get("entities"))
                .and_then(NbtValue::as_list)
                .is_none()
            {
                self.scene.warn(format!(
                    "{name}, chunk ({cx}, {cz}): missing or invalid entity list"
                ));
            } else {
                ingest_entity_chunk(&mut self.scene, &root, self.assets);
            }
            true
        });
    }

    fn finish(mut self) -> Result<WorldScene, String> {
        if !self.scene.has_data && !self.scene.warnings.is_empty() {
            return Err(format!(
                "no renderable terrain after world load: {}",
                self.scene.warnings.join("; ")
            ));
        }
        for ch in self.scene.chunks.values_mut() {
            ch.max_section_y = ch.sections.keys().copied().max().unwrap_or(i32::MIN);
        }
        if self.scene.has_data && !self.scene.has_light {
            self.scene.compute_lighting();
        }
        Ok(self.scene)
    }
}

fn is_region_path(name: &str) -> bool {
    name.starts_with("world/region/") || name.starts_with("region/")
}

fn is_entity_path(name: &str) -> bool {
    name.starts_with("world/entities/") || name.starts_with("entities/")
}

fn section_palette<'a>(
    section: &'a FxHashMap<String, NbtValue>,
    indices: &mut [u16],
) -> Result<Option<&'a [NbtValue]>, &'static str> {
    let Some(states) = section.get("block_states") else {
        if section.contains_key("Palette") || section.contains_key("BlockStates") {
            return Err("legacy block states");
        }
        return Ok(None); // Anvil also stores light-only sections.
    };
    let states = states
        .as_compound()
        .ok_or("block_states is not a compound")?;
    let palette = states
        .get("palette")
        .and_then(NbtValue::as_list)
        .filter(|palette| (1..=4096).contains(&palette.len()))
        .ok_or("missing or invalid palette list")?;
    match states.get("data") {
        Some(data) => decode_packed_indices(
            data.as_long_array()
                .ok_or("packed data is not a long array")?,
            palette.len(),
            indices,
        )?,
        None if palette.len() > 1 => return Err("missing packed data for a multi-entry palette"),
        None => {}
    }
    Ok(Some(palette))
}

fn ingest_region_chunk(
    scene: &mut WorldScene,
    cx: i32,
    cz: i32,
    root: &mut FxHashMap<String, NbtValue>,
    assets: Option<&AssetPack>,
) -> bool {
    let mut added_any = false;
    let Some(NbtValue::List(secs)) = root.get_mut("sections") else {
        scene.warn(format!("chunk ({cx}, {cz}): missing or invalid sections"));
        return false;
    };

    let mut pending_sections: Vec<(i32, SectionData)> = Vec::new();
    let mut pending_lights: Vec<(i32, i32, i32, u8)> = Vec::new();
    let mut unpacked = [0u16; 4096];

    let mut seen_sections = FxHashSet::default();
    'sections: for sec_val in secs.iter_mut() {
        let NbtValue::Compound(sm) = sec_val else {
            scene.warn(format!("chunk ({cx}, {cz}): section is not a compound"));
            continue;
        };
        let Some(sy) = sm
            .get("Y")
            .and_then(NbtValue::as_i32)
            .filter(|&y| i8::try_from(y).is_ok())
        else {
            scene.warn(format!("chunk ({cx}, {cz}): missing or invalid section Y"));
            continue;
        };
        if !seen_sections.insert(sy) {
            scene.warn(format!("chunk ({cx}, {cz}): duplicate section Y={sy}"));
            continue;
        }
        let sky_l = sm.get_mut("SkyLight").and_then(NbtValue::take_light_array);
        let blk_l = sm
            .get_mut("BlockLight")
            .and_then(NbtValue::take_light_array);
        if sky_l.is_some() || blk_l.is_some() {
            scene.has_light = true;
        }

        let mut pal_ids: Vec<u16> = Vec::new();
        let mut invisible_lights: Vec<u8> = Vec::new();
        let mut has_non_air = false;
        let mut has_light_block = false;

        let palette = match section_palette(sm, &mut unpacked) {
            Ok(palette) => palette,
            Err(err) => {
                scene.warn(format!(
                    "chunk ({cx}, {cz}), section Y={sy}: corrupt palette: {err}"
                ));
                continue;
            }
        };
        if let Some(pal_raw) = palette {
            pal_ids.resize(pal_raw.len(), 0);
            invisible_lights.resize(pal_raw.len(), 0);
            for (i, p) in pal_raw.iter().enumerate() {
                let Some(pm) = p.as_compound() else {
                    scene.warn(format!("chunk ({cx}, {cz}), section Y={sy}: corrupt palette: entry {i} is not a compound"));
                    continue 'sections;
                };
                let Some(raw_name) = pm
                    .get("Name")
                    .and_then(NbtValue::as_str)
                    .filter(|s| !s.is_empty())
                else {
                    scene.warn(format!("chunk ({cx}, {cz}), section Y={sy}: corrupt palette: invalid Name in entry {i}"));
                    continue 'sections;
                };
                let full_name = if raw_name.contains(':') {
                    raw_name.to_owned()
                } else {
                    format!("minecraft:{raw_name}")
                };
                let mut props = BTreeMap::new();
                if let Some(properties) = pm.get("Properties") {
                    let Some(properties) = properties.as_compound() else {
                        scene.warn(format!("chunk ({cx}, {cz}), section Y={sy}: corrupt palette: invalid Properties in entry {i}"));
                        continue 'sections;
                    };
                    for (key, value) in properties {
                        let Some(value) = value.as_str() else {
                            scene.warn(format!("chunk ({cx}, {cz}), section Y={sy}: corrupt palette: non-string property in entry {i}"));
                            continue 'sections;
                        };
                        props.insert(key.clone(), value.to_owned());
                    }
                }
                if short_block_name(&full_name) == "light" {
                    let lvl: u8 = props
                        .get("level")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(15);
                    if lvl > 0 {
                        invisible_lights[i] = lvl.min(15);
                        has_light_block = true;
                    }
                    continue;
                }
                let id = scene.intern_def(&full_name, &props, assets);
                pal_ids[i] = id;
                if id != 0 {
                    has_non_air = true;
                }
            }

            if !has_non_air && !has_light_block {
                if sky_l.is_some() || blk_l.is_some() {
                    pending_sections.push((
                        sy,
                        SectionData {
                            uniform: 0,
                            blocks: None,
                            sky_light: sky_l,
                            block_light: blk_l,
                        },
                    ));
                }
                continue;
            }

            if pal_ids.len() == 1 {
                if pal_ids[0] != 0 {
                    pending_sections.push((
                        sy,
                        SectionData {
                            uniform: pal_ids[0],
                            blocks: None,
                            sky_light: sky_l,
                            block_light: blk_l,
                        },
                    ));
                    added_any = true;
                    scene.update_bounds(cx, sy, cz);
                }
                continue;
            }

            let mut blocks = Box::new([0u16; 4096]);
            let mut non_empty = false;
            for (i, &pi_u16) in unpacked.iter().enumerate() {
                let pi = pi_u16 as usize;
                if invisible_lights[pi] > 0 && pending_lights.len() < 512 {
                    let (ly, lz, lx) = ((i >> 8) & 15, (i >> 4) & 15, i & 15);
                    pending_lights.push((
                        cx * 16 + lx as i32,
                        sy * 16 + ly as i32,
                        cz * 16 + lz as i32,
                        invisible_lights[pi],
                    ));
                    continue;
                }
                let id = pal_ids[pi];
                if id == 0 {
                    continue;
                }
                blocks[i] = id;
                non_empty = true;
                let lvl = scene.defs[id as usize].light_level;
                if lvl > 0 && pending_lights.len() < 512 {
                    let (ly, lz, lx) = ((i >> 8) & 15, (i >> 4) & 15, i & 15);
                    pending_lights.push((
                        cx * 16 + lx as i32,
                        sy * 16 + ly as i32,
                        cz * 16 + lz as i32,
                        lvl,
                    ));
                }
            }
            if non_empty {
                pending_sections.push((
                    sy,
                    SectionData {
                        uniform: 0,
                        blocks: Some(blocks),
                        sky_light: sky_l,
                        block_light: blk_l,
                    },
                ));
                added_any = true;
                scene.update_bounds(cx, sy, cz);
            } else if sky_l.is_some() || blk_l.is_some() {
                pending_sections.push((
                    sy,
                    SectionData {
                        uniform: 0,
                        blocks: None,
                        sky_light: sky_l,
                        block_light: blk_l,
                    },
                ));
            }
        }
    }

    if !pending_sections.is_empty() || !pending_lights.is_empty() {
        let ch = scene.chunks.entry((cx, cz)).or_default();
        for (sy, sec) in pending_sections {
            ch.sections.insert(sy, sec);
        }
        ch.lights.extend(pending_lights);
    }
    ingest_block_entities(scene, cx, cz, root, assets);
    ingest_signs(scene, root, assets);
    ingest_entity_chunk(scene, root, assets);
    added_any
}

fn ingest_block_entities(
    scene: &mut WorldScene,
    cx: i32,
    cz: i32,
    root: &FxHashMap<String, NbtValue>,
    assets: Option<&AssetPack>,
) {
    let (Some(assets), Some(entities)) = (
        assets,
        root.get("block_entities").and_then(NbtValue::as_list),
    ) else {
        return;
    };
    let mut seen = FxHashSet::default();
    for tags in entities.iter().filter_map(NbtValue::as_compound) {
        let Some(id) = tags.get("id").and_then(NbtValue::as_str) else {
            continue;
        };
        let (namespace, id) = crate::assets::split_ns(id);
        let [Some(x), Some(y), Some(z)] =
            ["x", "y", "z"].map(|key| tags.get(key).and_then(NbtValue::as_i32))
        else {
            continue;
        };
        if namespace != "minecraft" || floor_div16(x) != cx || floor_div16(z) != cz {
            continue;
        }
        let block = &scene.defs[usize::from(scene.block_id_at(x, y, z))];
        let Some(props) = &block.block_entity_props else {
            continue;
        };
        if block_entity::kind(&block.name) != Some(id) || !seen.insert((x, y, z)) {
            continue;
        }
        let Some((model, replace)) = block_entity::bake(assets, &block.name, props, tags) else {
            continue;
        };
        let anchor = [f64::from(x), f64::from(y), f64::from(z)];
        if let Some(bounds) = push_display(
            scene,
            &Affine3x4::translation(anchor[0], anchor[1], anchor[2]),
            Affine3x4::IDENTITY,
            Affine3x4::IDENTITY,
            Some(Arc::new(model)),
            Texel::default(),
            None,
            0,
            anchor,
            0.0,
            0.0,
            false,
        ) {
            for (x, y, z) in [
                (bounds.min_x, bounds.min_y, bounds.min_z),
                (bounds.max_x, bounds.max_y, bounds.max_z),
            ] {
                scene.update_bounds(
                    floor_div16(x.floor() as i32),
                    floor_div16(y.floor() as i32),
                    floor_div16(z.floor() as i32),
                );
            }
            if replace {
                scene
                    .chunks
                    .get_mut(&(cx, cz))
                    .expect("block entity chunk")
                    .replaced_blocks
                    .insert((x, y, z));
            }
        }
    }
}

fn ingest_signs(
    scene: &mut WorldScene,
    root: &FxHashMap<String, NbtValue>,
    assets: Option<&AssetPack>,
) {
    let Some(entities) = root.get("block_entities").and_then(NbtValue::as_list) else {
        return;
    };
    let Some(font) = assets.and_then(AssetPack::font) else {
        return;
    };
    for entity in entities.iter().filter_map(NbtValue::as_compound) {
        if !matches!(
            entity
                .get("id")
                .and_then(NbtValue::as_str)
                .map(short_block_name),
            Some("sign" | "hanging_sign")
        ) {
            continue;
        }
        let [Some(x), Some(y), Some(z)] =
            ["x", "y", "z"].map(|key| entity.get(key).and_then(NbtValue::as_i32))
        else {
            continue;
        };
        let block = &scene.defs[usize::from(scene.block_id_at(x, y, z))];
        let Some(sign) = &block.sign else { continue };
        if block.model.is_none() {
            continue;
        }
        let anchor = [f64::from(x), f64::from(y), f64::from(z)];
        let base = Affine3x4::translation(anchor[0], anchor[1], anchor[2]).mul(&sign.transform);
        let board = sign.board;
        let (scale, width) = if sign.hanging {
            (0.0125, 60.0)
        } else {
            (0.010, 90.0)
        };
        let center_y = (board.min_y + board.max_y) * 0.5;
        let mut elements = Vec::new();
        for (key, face, z) in [
            ("front_text", FACE_SOUTH, board.max_z + 0.0004),
            ("back_text", FACE_NORTH, board.min_z - 0.0004),
        ] {
            let Some(side) = entity.get(key).and_then(NbtValue::as_compound) else {
                continue;
            };
            let Some(lines) = side.get("messages").and_then(NbtValue::as_list) else {
                continue;
            };
            let glowing = side
                .get("has_glowing_text")
                .and_then(NbtValue::as_i32)
                .unwrap_or(0)
                != 0;
            let color = dye_rgb(
                side.get("color")
                    .and_then(NbtValue::as_str)
                    .unwrap_or("black"),
            );
            let color = if glowing {
                color
            } else {
                color.map(|c| (f32::from(c) * 0.4) as u8)
            };
            for (line, message) in lines.iter().take(4).enumerate() {
                let Some(raw) = message.as_str() else {
                    continue;
                };
                let baked = text::bake_sign_line(&font, raw, width, color, glowing);
                if !baked.tex.pix.iter().any(|t| t.a > 12) {
                    continue;
                }
                let k = text::OVERSAMPLE as f64;
                let half_width = f64::from(baked.width_px) * scale * 0.5;
                let top = center_y + (2.0 - line as f64) * f64::from(text::LINE_ADVANCE_PX) * scale;
                let min_x = if face == FACE_SOUTH {
                    0.5 - half_width
                } else {
                    0.5 + half_width - baked.tex.w as f64 / k * scale
                };
                let bb = Aabb::new(
                    min_x,
                    top - baked.tex.h as f64 / k * scale,
                    z - 0.0001,
                    min_x + baked.tex.w as f64 / k * scale,
                    top,
                    z + 0.0001,
                );
                let mut faces: [BakedFace; 6] = Default::default();
                faces[face] = BakedFace {
                    present: true,
                    tex: Some(Arc::new(baked.tex)),
                    shade: false,
                    emissive: glowing,
                    ..Default::default()
                };
                elements.push(BakedElement {
                    box_aabb: bb,
                    faces,
                    has_rot: false,
                    inv_mat: Affine3x4::IDENTITY,
                    fwd_rot: Affine3x4::IDENTITY.linear_mat3(),
                    bounds: bb,
                    single_sided: true,
                });
            }
        }
        if !elements.is_empty() {
            let model = BakedModel {
                elements,
                full_opaque: false,
                is_full_cube: false,
                transparent: true,
                is_water: false,
                cull_same_neighbor: false,
                light_level: 0,
            };
            push_display(
                scene,
                &base,
                Affine3x4::IDENTITY,
                Affine3x4::IDENTITY,
                Some(Arc::new(model)),
                Texel::default(),
                None,
                0,
                anchor,
                0.0,
                0.0,
                false,
            );
        }
    }
}

pub(crate) fn dye_rgb(name: &str) -> [u8; 3] {
    match name {
        "white" => [249, 255, 254],
        "orange" => [249, 128, 29],
        "magenta" => [199, 78, 189],
        "light_blue" => [58, 179, 218],
        "yellow" => [254, 216, 61],
        "lime" => [128, 199, 31],
        "pink" => [243, 139, 170],
        "gray" => [71, 79, 82],
        "light_gray" => [157, 157, 151],
        "cyan" => [22, 156, 156],
        "purple" => [137, 50, 184],
        "blue" => [60, 68, 170],
        "brown" => [131, 84, 50],
        "green" => [94, 124, 22],
        "red" => [176, 46, 38],
        _ => [0; 3],
    }
}

fn ingest_entity_chunk(
    scene: &mut WorldScene,
    root: &FxHashMap<String, NbtValue>,
    assets: Option<&AssetPack>,
) {
    for key in ["Entities", "entities"] {
        let Some(list) = root.get(key).and_then(NbtValue::as_list) else {
            continue;
        };
        for item in list {
            let Some(em) = item.as_compound() else {
                scene.entity_warnings.skipped_entities += 1;
                continue;
            };
            let Some(eid) = em.get("id").and_then(NbtValue::as_str) else {
                scene.entity_warnings.skipped_entities += 1;
                continue;
            };
            let kind = short_block_name(eid);
            if !matches!(kind, "block_display" | "item_display" | "text_display") {
                if let Some(decor) = Decoration::bake(kind, em, assets) {
                    let (x, y, z) = decor.transform.apply_point(0.0, 0.0, 0.0);
                    if let Some(bounds) = push_display(
                        scene,
                        &decor.transform,
                        Affine3x4::IDENTITY,
                        Affine3x4::IDENTITY,
                        Some(Arc::new(decor.model)),
                        Texel::default(),
                        None,
                        0,
                        [x, y, z],
                        0.0,
                        0.0,
                        false,
                    ) {
                        for (x, y, z) in [
                            (bounds.min_x, bounds.min_y, bounds.min_z),
                            (bounds.max_x, bounds.max_y, bounds.max_z),
                        ] {
                            scene.update_bounds(
                                floor_div16(x.floor() as i32),
                                floor_div16(y.floor() as i32),
                                floor_div16(z.floor() as i32),
                            );
                        }
                        scene.entity_warnings.missing_painting_textures +=
                            usize::from(decor.missing_painting_texture);
                        continue;
                    }
                }
                scene.entity_warnings.skipped_entities += 1;
                continue;
            }
            let Some(pos) = em.get("Pos").and_then(NbtValue::as_list) else {
                continue;
            };
            if pos.len() != 3 {
                continue;
            }
            let (Some(px), Some(py), Some(pz)) =
                (pos[0].as_f64(), pos[1].as_f64(), pos[2].as_f64())
            else {
                continue;
            };

            let (yaw, pitch) = match em.get("Rotation").and_then(NbtValue::as_list) {
                Some(r) if r.len() == 2 => {
                    (r[0].as_f64().unwrap_or(0.0), r[1].as_f64().unwrap_or(0.0))
                }
                _ => (0.0, 0.0),
            };
            let brightness_override =
                em.get("brightness")
                    .and_then(NbtValue::as_compound)
                    .map(|b| {
                        let sk = b
                            .get("sky")
                            .and_then(NbtValue::as_i32)
                            .unwrap_or(15)
                            .clamp(0, 15) as u8;
                        let bl = b
                            .get("block")
                            .and_then(NbtValue::as_i32)
                            .unwrap_or(0)
                            .clamp(0, 15) as u8;
                        (sk, bl)
                    });
            let billboard = parse_billboard(em.get("billboard"));
            let see_through = em
                .get("see_through")
                .and_then(NbtValue::as_i32)
                .unwrap_or(0)
                != 0;
            let base = entity_base(px, py, pz, yaw, pitch);
            let tail_nbt = parse_transformation_tail(em.get("transformation"));
            let anchor = [px, py, pz];

            match kind {
                "block_display" => {
                    let Some(bs) = em.get("block_state").and_then(NbtValue::as_compound) else {
                        continue;
                    };
                    let Some(raw_name) = bs.get("Name").and_then(NbtValue::as_str) else {
                        continue;
                    };
                    let full_name = if raw_name.contains(':') {
                        raw_name.to_owned()
                    } else {
                        format!("minecraft:{raw_name}")
                    };
                    let short = short_block_name(&full_name);
                    if is_air_or_invisible(short) {
                        continue;
                    }
                    let mut props = BTreeMap::new();
                    if let Some(pr) = bs.get("Properties").and_then(NbtValue::as_compound) {
                        for (k, v) in pr {
                            if let Some(sv) = v.as_str() {
                                props.insert(k.clone(), sv.to_owned());
                            }
                        }
                    }
                    let cache_key = canonical_block_key(&full_name, &props);
                    let model =
                        assets.and_then(|ap| ap.resolve_model(&full_name, &props, &cache_key));
                    push_display(
                        scene,
                        &base,
                        tail_nbt,
                        Affine3x4::IDENTITY,
                        model,
                        fallback_color_for(short),
                        brightness_override,
                        billboard,
                        anchor,
                        yaw,
                        pitch,
                        see_through,
                    );
                }
                "item_display" => {
                    let id = em
                        .get("item")
                        .and_then(NbtValue::as_compound)
                        .and_then(|m| m.get("id"))
                        .and_then(NbtValue::as_str);
                    let Some(id) = id else { continue };
                    let full = if id.contains(':') {
                        id.to_owned()
                    } else {
                        format!("minecraft:{id}")
                    };
                    let short = short_block_name(&full);
                    let mode = em
                        .get("item_display")
                        .and_then(NbtValue::as_str)
                        .unwrap_or("none");
                    // Vanilla ItemDisplayRenderer rotates the item 180deg about Y
                    // after the entity transform, then applies the mode
                    // `display` transform about the model centre.
                    let center = Affine3x4::translation(-0.5, -0.5, -0.5);
                    if let Some(baked) = assets.and_then(|ap| ap.resolve_item(&full)) {
                        let extra = Affine3x4::from_axis_angle(0.0, 1.0, 0.0, std::f64::consts::PI)
                            .mul(&baked.display_matrix(mode))
                            .mul(&center);
                        push_display(
                            scene,
                            &base,
                            tail_nbt,
                            extra,
                            Some(baked.model.clone()),
                            fallback_color_for(short),
                            brightness_override,
                            billboard,
                            anchor,
                            yaw,
                            pitch,
                            see_through,
                        );
                    } else {
                        push_display(
                            scene,
                            &base,
                            tail_nbt,
                            center,
                            None,
                            fallback_color_for(short),
                            brightness_override,
                            billboard,
                            anchor,
                            yaw,
                            pitch,
                            see_through,
                        );
                    }
                }
                "text_display" => {
                    let Some((model, _)) = bake_text_display(assets, em) else {
                        continue;
                    };
                    push_display(
                        scene,
                        &base,
                        tail_nbt,
                        Affine3x4::IDENTITY,
                        Some(Arc::new(model)),
                        Texel {
                            r: 255,
                            g: 255,
                            b: 255,
                            a: 255,
                        },
                        brightness_override,
                        billboard,
                        anchor,
                        yaw,
                        pitch,
                        see_through,
                    );
                }
                _ => {}
            }
        }
    }
}

/// Entity position/orientation part of the 1.21 `DisplayRenderer` matrix:
/// `Translate(Pos) * RotY(-yaw) * RotX(pitch)`.
fn entity_base(px: f64, py: f64, pz: f64, yaw_deg: f64, pitch_deg: f64) -> Affine3x4 {
    let mut base = Affine3x4::translation(px, py, pz);
    if yaw_deg.abs() > 1e-4 {
        base = base.mul(&Affine3x4::from_axis_angle(
            0.0,
            1.0,
            0.0,
            (-yaw_deg).to_radians(),
        ));
    }
    if pitch_deg.abs() > 1e-4 {
        base = base.mul(&Affine3x4::from_axis_angle(
            1.0,
            0.0,
            0.0,
            pitch_deg.to_radians(),
        ));
    }
    base
}

/// Builds Minecraft 1.21 `DisplayRenderer` world-space affine matrix:
/// `Translate(Pos) * RotY(-yaw) * RotX(pitch) * Transform`.
#[cfg(test)]
fn parse_display_transform(
    px: f64,
    py: f64,
    pz: f64,
    yaw_deg: f64,
    pitch_deg: f64,
    raw: Option<&NbtValue>,
) -> Affine3x4 {
    entity_base(px, py, pz, yaw_deg, pitch_deg).mul(&parse_transformation_tail(raw))
}

/// Entity `transformation` NBT (translation + quaternion rotations + scale),
/// or the raw 16-float matrix form.
fn parse_transformation_tail(raw: Option<&NbtValue>) -> Affine3x4 {
    let Some(raw) = raw else {
        return Affine3x4::IDENTITY;
    };
    if let Some(list) = raw.as_list()
        && list.len() == 16
    {
        let mut m = [0.0f64; 12];
        for (dst, src) in m.iter_mut().zip(list.iter().take(12)) {
            *dst = src.as_f64().unwrap_or(0.0);
        }
        return Affine3x4(m);
    }
    let Some(tr) = raw.as_compound() else {
        return Affine3x4::IDENTITY;
    };
    let (tx, ty, tz) = match tr.get("translation").and_then(NbtValue::as_list) {
        Some(tl) if tl.len() == 3 => (
            tl[0].as_f64().unwrap_or(0.0),
            tl[1].as_f64().unwrap_or(0.0),
            tl[2].as_f64().unwrap_or(0.0),
        ),
        _ => (0.0, 0.0, 0.0),
    };
    let (sx, sy, sz) = match tr.get("scale").and_then(NbtValue::as_list) {
        Some(sc) if sc.len() == 3 => {
            let safe = |v: Option<f64>| v.filter(|x| x.abs() > 1e-4).unwrap_or(1.0);
            (
                safe(sc[0].as_f64()),
                safe(sc[1].as_f64()),
                safe(sc[2].as_f64()),
            )
        }
        _ => (1.0, 1.0, 1.0),
    };
    let left_r = parse_nbt_rotation(tr.get("left_rotation"));
    let right_r = parse_nbt_rotation(tr.get("right_rotation"));
    Affine3x4::translation(tx, ty, tz)
        .mul(&left_r)
        .mul(&Affine3x4::scale(sx, sy, sz))
        .mul(&right_r)
}

fn parse_billboard(raw: Option<&NbtValue>) -> u8 {
    match raw {
        Some(NbtValue::String(s)) => match s.as_str() {
            "vertical" => 1,
            "horizontal" => 2,
            "center" => 3,
            _ => 0,
        },
        Some(v) => match v.as_i32() {
            Some(1) => 1,
            Some(2) => 2,
            Some(3) => 3,
            _ => 0,
        },
        None => 0,
    }
}

/// Composes `base * tail_nbt * extra`, derives bounds (conservative sphere for
/// billboards, whose orientation is camera-dependent), and files the entity
/// into every overlapped chunk plus the see-through overlay list.
#[allow(clippy::too_many_arguments)]
fn push_display(
    scene: &mut WorldScene,
    base: &Affine3x4,
    tail_nbt: Affine3x4,
    extra: Affine3x4,
    model: Option<Arc<BakedModel>>,
    fallback_color: Texel,
    brightness_override: Option<(u8, u8)>,
    billboard: u8,
    anchor: [f64; 3],
    yaw: f64,
    pitch: f64,
    see_through: bool,
) -> Option<Aabb> {
    let tail = tail_nbt.mul(&extra);
    let fwd = base.mul(&tail);
    let inv = fwd.invert()?;
    let local_bounds = match &model {
        Some(m) if !m.elements.is_empty() => m
            .elements
            .iter()
            .skip(1)
            .fold(m.elements[0].bounds, |acc, e| acc.union(e.bounds)),
        _ => Aabb::UNIT,
    };
    let world_fixed = local_bounds.transform(&fwd);
    if world_fixed.max_x - world_fixed.min_x > 32.0
        || world_fixed.max_y - world_fixed.min_y > 32.0
        || world_fixed.max_z - world_fixed.min_z > 32.0
    {
        return None;
    }
    // Billboards rotate about the anchor per shot: bound the whole sphere.
    let bounds = if billboard == 0 {
        world_fixed
    } else {
        let corners = [
            (world_fixed.min_x, world_fixed.min_y, world_fixed.min_z),
            (world_fixed.min_x, world_fixed.min_y, world_fixed.max_z),
            (world_fixed.min_x, world_fixed.max_y, world_fixed.min_z),
            (world_fixed.min_x, world_fixed.max_y, world_fixed.max_z),
            (world_fixed.max_x, world_fixed.min_y, world_fixed.min_z),
            (world_fixed.max_x, world_fixed.min_y, world_fixed.max_z),
            (world_fixed.max_x, world_fixed.max_y, world_fixed.min_z),
            (world_fixed.max_x, world_fixed.max_y, world_fixed.max_z),
        ];
        let mut r = 0.0f64;
        for (x, y, z) in corners {
            let d = ((x - anchor[0]).powi(2) + (y - anchor[1]).powi(2) + (z - anchor[2]).powi(2))
                .sqrt();
            r = r.max(d);
        }
        Aabb::new(
            anchor[0] - r,
            anchor[1] - r,
            anchor[2] - r,
            anchor[0] + r,
            anchor[1] + r,
            anchor[2] + r,
        )
    };
    let fwd_rot = Affine3x4::normal_matrix_from_inverse(&inv);
    let de = DisplayEntity {
        bounds,
        inv_mat: inv,
        fwd_rot,
        model,
        fallback_color,
        brightness_override,
        billboard,
        anchor,
        yaw,
        pitch,
        tail,
        see_through,
    };

    let c_min_x = floor_div16(bounds.min_x.floor() as i32);
    let c_max_x = floor_div16(bounds.max_x.floor() as i32);
    let c_min_z = floor_div16(bounds.min_z.floor() as i32);
    let c_max_z = floor_div16(bounds.max_z.floor() as i32);
    let mut stored = false;
    for dcz in c_min_z..=c_max_z {
        for dcx in c_min_x..=c_max_x {
            let ch = scene.chunks.entry((dcx, dcz)).or_default();
            if ch.displays.len() < 512 {
                ch.displays.push(de.clone());
                stored = true;
            }
        }
    }
    if see_through && scene.overlays.len() < 512 {
        scene.overlays.push(de);
        stored = true;
    }
    stored.then_some(bounds)
}

/// Bakes a `text_display` entity: vanilla font shaping at 1/40 block per font
/// pixel, origin at the text-block centre, background quad behind the ink.
fn bake_text_display(
    assets: Option<&AssetPack>,
    em: &FxHashMap<String, NbtValue>,
) -> Option<(BakedModel, bool)> {
    let raw = em.get("text").and_then(NbtValue::as_str).unwrap_or("");
    let line_width = em
        .get("line_width")
        .and_then(NbtValue::as_f64)
        .unwrap_or(200.0) as f32;
    let alignment = em
        .get("alignment")
        .and_then(NbtValue::as_str)
        .unwrap_or("center");
    let mut bg = em
        .get("background")
        .and_then(NbtValue::as_i32)
        .unwrap_or(0x4000_0000) as u32;
    if em
        .get("default_background")
        .and_then(NbtValue::as_i32)
        .unwrap_or(0)
        != 0
    {
        bg = 0x4000_0000;
    }
    // A signed NBT byte: -1 (default) is 255, -128 is 128.
    let opacity = em
        .get("text_opacity")
        .and_then(NbtValue::as_i32)
        .unwrap_or(-1)
        & 0xFF;
    let shadow = em.get("shadow").and_then(NbtValue::as_i32).unwrap_or(0) != 0;
    let see_through = em
        .get("see_through")
        .and_then(NbtValue::as_i32)
        .unwrap_or(0)
        != 0;
    let font = assets?.font()?;
    let baked = text::bake_text(
        font.as_ref(),
        raw,
        line_width,
        alignment,
        opacity as u8,
        shadow,
    );
    let s = FONT_SCALE;
    let mut elements = Vec::new();
    let has_ink = baked.tex.pix.iter().any(|t| t.a > 12);
    if has_ink && baked.width_px > 0.0 && baked.height_px > 0.0 {
        // Vanilla TextDisplayRenderer: PoseStack RotY(PI) * Scale(-0.025) *
        // Translate(1-w/2, -h, 0). In entity-local space (after Base*Tail)
        // the ink spans x 0.025*(1-w/2)..0.025*(w/2+1), y 0..0.025*h,
        // bottom-center anchored at Pos, front facing +Z (south).
        let w = baked.width_px as f64;
        let hgt = baked.height_px as f64;
        let x0 = s * (1.0 - w / 2.0);
        let x1 = s * (w / 2.0 + 1.0);
        let y1 = s * hgt;
        let bb = Aabb::new(x0, 0.0, -0.0002, x1, y1, 0.0002);
        let tex = Arc::new(baked.tex);
        let bg_a = tex.has_translucent;
        let k = text::OVERSAMPLE as f32;
        let u1 = baked.width_px * k / tex.w as f32;
        let v1 = baked.height_px * k / tex.h as f32;
        let mut faces: [BakedFace; 6] = Default::default();
        faces[FACE_SOUTH] = BakedFace {
            present: true,
            tex: Some(tex.clone()),
            u0: 0.0,
            v0: 0.0,
            u1,
            v1,
            uv_rot: 0,
            tint: [1.0, 1.0, 1.0],
            shade: false,
            translucent: bg_a,
            // Vanilla TextDisplayRenderer passes the entity light coords, so
            // ink follows world lighting (verified: torch-lit room renders
            // warm-dim, not fullbright). Fullbright only via brightness NBT.
            emissive: false,
        };
        elements.push(BakedElement {
            box_aabb: bb,
            faces,
            has_rot: false,
            inv_mat: Affine3x4::IDENTITY,
            fwd_rot: Mat3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            bounds: bb,
            single_sided: true,
        });
    }
    let bg_a = ((bg >> 24) & 0xFF) as u8;
    if bg_a > 12 {
        // Vanilla background quad: rect (-1,-1)..(w,h) in text pixels, through
        // the same RotY(PI)*Scale(-0.025)*Translate(1-w/2,-h,0) as the ink:
        // x in [-w/2, w/2+1]*s, y in [0, h+1]*s.
        let w = baked.width_px as f64;
        let hgt = baked.height_px as f64;
        let x0 = s * (-w / 2.0);
        let x1 = s * (w / 2.0 + 1.0);
        let y0 = 0.0;
        let y1 = s * (hgt + 1.0);
        let bb = Aabb::new(x0, y0, -0.0012, x1, y1, -0.0004);
        let solid = Arc::new(TexImage {
            w: 1,
            h: 1,
            pix: vec![Texel {
                r: ((bg >> 16) & 0xFF) as u8,
                g: ((bg >> 8) & 0xFF) as u8,
                b: (bg & 0xFF) as u8,
                a: bg_a,
            }],
            has_transparent: bg_a < 250,
            has_translucent: bg_a < 250,
        });
        let mut faces: [BakedFace; 6] = Default::default();
        faces[FACE_SOUTH] = BakedFace {
            present: true,
            tex: Some(solid.clone()),
            u0: 0.0,
            v0: 0.0,
            u1: 1.0,
            v1: 1.0,
            uv_rot: 0,
            tint: [1.0, 1.0, 1.0],
            shade: false,
            translucent: bg_a < 250,
            // Same draw call as the ink: follows world lighting too.
            emissive: false,
        };
        elements.push(BakedElement {
            box_aabb: bb,
            faces,
            has_rot: false,
            inv_mat: Affine3x4::IDENTITY,
            fwd_rot: Mat3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            bounds: bb,
            single_sided: true,
        });
    }
    if elements.is_empty() {
        return None;
    }
    Some((
        BakedModel {
            elements,
            full_opaque: false,
            is_full_cube: false,
            transparent: true,
            is_water: false,
            cull_same_neighbor: false,
            light_level: 0,
        },
        see_through,
    ))
}

fn parse_nbt_rotation(raw: Option<&NbtValue>) -> Affine3x4 {
    let Some(raw) = raw else {
        return Affine3x4::IDENTITY;
    };
    if let Some(list) = raw.as_list()
        && list.len() == 4
    {
        return Affine3x4::from_quat(
            list[0].as_f64().unwrap_or(0.0),
            list[1].as_f64().unwrap_or(0.0),
            list[2].as_f64().unwrap_or(0.0),
            list[3].as_f64().unwrap_or(1.0),
        );
    }
    if let Some(comp) = raw.as_compound()
        && let Some(angle) = comp.get("angle").and_then(NbtValue::as_f64)
        && let Some(axis) = comp.get("axis").and_then(NbtValue::as_list)
        && axis.len() == 3
    {
        return Affine3x4::from_axis_angle(
            axis[0].as_f64().unwrap_or(0.0),
            axis[1].as_f64().unwrap_or(1.0),
            axis[2].as_f64().unwrap_or(0.0),
            angle,
        );
    }
    Affine3x4::IDENTITY
}

pub fn canonical_block_key(full_name: &str, props: &BTreeMap<String, String>) -> String {
    if props.is_empty() {
        return full_name.to_owned();
    }
    let mut out = String::with_capacity(full_name.len() + props.len() * 12);
    out.push_str(full_name);
    for (k, v) in props {
        out.push('|');
        out.push_str(k);
        out.push('=');
        out.push_str(v);
    }
    out
}

fn fallback_color_for(short: &str) -> Texel {
    let (r, g, b, a) = match short {
        s if s.contains("water") => (63, 118, 228, 185),
        s if s.contains("grass") => (124, 179, 86, 255),
        s if s.contains("sand") => (219, 207, 163, 255),
        s if s.contains("oak") || s.contains("wood") || s.contains("plank") => (162, 130, 78, 255),
        s if s.contains("brick") => (150, 97, 83, 255),
        s if s.contains("white") || s.contains("quartz") || s.contains("snow") => {
            (225, 227, 230, 255)
        }
        s if s.contains("black") || s.contains("obsidian") || s.contains("basalt") => {
            (58, 60, 66, 255)
        }
        s if s.contains("red") => (168, 62, 56, 255),
        s if s.contains("blue") => (66, 98, 168, 255),
        s if s.contains("green") || s.contains("leaves") => (88, 135, 62, 255),
        s if s.contains("yellow") || s.contains("gold") => (214, 184, 72, 255),
        s if s.contains("glass") => (190, 220, 235, 110),
        _ => (136, 136, 136, 255),
    };
    Texel { r, g, b, a }
}

// --- Bounded LRU scene cache for persistent worker mode ---

#[derive(Debug, Clone, PartialEq, Eq)]
struct CacheKey {
    path: PathBuf,
    size: u64,
    modified: Option<SystemTime>,
}

pub struct SceneCache {
    entries: Mutex<Vec<(CacheKey, Arc<WorldScene>)>>,
}

impl Default for SceneCache {
    fn default() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
        }
    }
}

impl SceneCache {
    pub fn get(&self, path: &Path, assets: Option<&AssetPack>) -> Result<Arc<WorldScene>, String> {
        let abs = std::fs::canonicalize(path)
            .map_err(|e| format!("package path {}: {e}", path.display()))?;
        let meta =
            std::fs::metadata(&abs).map_err(|e| format!("package stat {}: {e}", abs.display()))?;
        let key = CacheKey {
            path: abs.clone(),
            size: meta.len(),
            modified: meta.modified().ok(),
        };

        if let Ok(mut guard) = self.entries.lock()
            && let Some(pos) = guard.iter().position(|(k, _)| *k == key)
        {
            let entry = guard.remove(pos);
            let scene = entry.1.clone();
            guard.push(entry);
            return Ok(scene);
        }

        let scene = Arc::new(load_world(&abs, assets)?);

        if let Ok(mut guard) = self.entries.lock() {
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
                guard.remove(pos);
            }
            if guard.len() >= MAX_CACHE_WORLDS {
                guard.remove(0);
            }
            guard.push((key, scene.clone()));
        }
        Ok(scene)
    }
}

#[inline]
pub fn normal_to_face(nx: i32, ny: i32, nz: i32) -> usize {
    if ny < 0 {
        FACE_DOWN
    } else if ny > 0 {
        FACE_UP
    } else if nz < 0 {
        FACE_NORTH
    } else if nz > 0 {
        FACE_SOUTH
    } else if nx < 0 {
        FACE_WEST
    } else {
        FACE_EAST
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_transform_matches_vanilla_translate_roty_rotx_order() {
        // Translate(Pos) * RotY(-yaw) * RotX(pitch) * identity transformation.
        let m = parse_display_transform(5.0, 66.0, 8.0, 30.0, 0.0, None);
        let (x, y, z) = m.apply_point(0.0, 0.0, 0.0);
        assert!((x - 5.0).abs() < 1e-9 && (y - 66.0).abs() < 1e-9 && (z - 8.0).abs() < 1e-9);
        // Local +Z (block corner axis) rotates toward +X for positive yaw.
        let (x1, _, z1) = m.apply_point(0.0, 0.0, 1.0);
        assert!(
            (x1 - (5.0 - 0.5)).abs() < 1e-9,
            "yaw 30 must swing +Z toward -X: {x1}"
        );
        assert!(
            (z1 - (8.0 + 0.8660254)).abs() < 1e-6,
            "yaw 30 keeps +Z mostly south: {z1}"
        );
    }

    #[test]
    fn billboard_strings_and_ints_map_to_modes() {
        assert_eq!(
            parse_billboard(Some(&NbtValue::String("fixed".to_owned()))),
            0
        );
        assert_eq!(
            parse_billboard(Some(&NbtValue::String("vertical".to_owned()))),
            1
        );
        assert_eq!(
            parse_billboard(Some(&NbtValue::String("horizontal".to_owned()))),
            2
        );
        assert_eq!(
            parse_billboard(Some(&NbtValue::String("center".to_owned()))),
            3
        );
        assert_eq!(parse_billboard(Some(&NbtValue::Int(3))), 3);
        assert_eq!(parse_billboard(None), 0);
    }
}
