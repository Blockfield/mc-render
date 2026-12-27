//! Minecraft Anvil world loader, compact section storage, block_display entities,
//! 15-level SkyLight & BlockLight BFS solver, and a byte-budgeted LRU scene cache
//! with idle TTL and negative caching of failed loads.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime};

use rustc_hash::{FxHashMap, FxHashSet};
use zip::ZipArchive;

use crate::assets::{
    AssetPack, BakedElement, BakedFace, BakedModel, FACE_DOWN, FACE_EAST, FACE_NORTH, FACE_SOUTH,
    FACE_UP, FACE_WEST, FluidTextures, FontPack, SignGeometry, Texel, VariantModels,
    block_light_level, is_air_or_invisible, is_leaves_name, short_block_name,
};
use crate::biome::{BiomeColors, PLAINS, biome_climate, biome_colors, redstone_color, stem_color};
use crate::math::{Aabb, Affine3x4, Mat3, floor_div16};
use crate::nbt::{
    Check, ContentId, EMPTY_CONTENT, MAX_EXTERNAL_BYTES, MAX_REGION_BYTES, MAX_REGION_NBT,
    NbtBudget, NbtValue, decode_packed_indices, parse_region_coords, parse_region_file_filtered,
    parse_region_filtered,
};
use crate::text::{self, FONT_SCALE};
use crate::{block_entity, decor::Decoration};

const MAX_SCENE_CHUNKS: usize = 16_384;
const MAX_CACHE_WORLDS: usize = 4;
const MAX_DISPLAY_REFERENCES: usize = 16_384;
const MAX_DISPLAY_ENTITIES: usize = 4096;
const MAX_DISPLAYS_PER_CHUNK: usize = 512;
/// Light sources seeded per chunk when light must be recomputed.
const MAX_CHUNK_LIGHTS: usize = 512;
const MAX_DISPLAY_CHUNKS: i64 = 256;
const MAX_DISPLAY_OVERLAYS: usize = 512;
const MAX_DISPLAY_TEXT_BYTES: usize = 32 << 20;
const LIGHT_DIRS: [(i32, i32, i32); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

#[derive(Debug, Clone)]
pub struct BlockDef {
    pub id: String,
    pub name: String,
    pub model: Option<Arc<BakedModel>>,
    pub fallback_color: Texel,
    pub opaque: bool,
    pub transparent: bool,
    pub is_water: bool,
    pub is_leaves: bool,
    pub cull_same_neighbor: bool,
    pub light_level: u8,
    /// Water or lava in this cell: the block itself (`fluid_only`) or a waterlogged block.
    pub fluid: Option<FluidDef>,
    /// The block is only a fluid; it has no model of its own.
    pub fluid_only: bool,
    /// Solid for fluid shaping: fluid heights ignore neighbours that block them.
    pub solid: bool,
    /// Block state value that drives the tint: wire `power`, stem `age`.
    pub tint_param: u8,
    /// Pre-baked weighted-variant combinations; the renderer picks one per position.
    pub variants: Option<VariantModels>,
    /// The state's own (first) variant draws nothing: choice `0` is skipped, never a
    /// fallback cube.
    pub first_invisible: bool,
    sign: Option<SignGeometry>,
    block_entity_props: Option<BTreeMap<String, String>>,
}

impl BlockDef {
    /// Model of the block at `(x, y, z)`: the weighted variant the client picks for
    /// that position, or the state's own model when choice `0` (every first entry)
    /// wins or no combination is baked for the choice. `None` means nothing is drawn
    /// there when `first_invisible`, else the caller falls back to a cube for a
    /// genuinely missing model.
    pub fn model_at(&self, x: i32, y: i32, z: i32) -> Option<&Arc<BakedModel>> {
        if let Some(v) = &self.variants {
            let choices = v.plan.choose(x, y, z);
            if choices != 0
                && let Some(m) = v.combos.get(&choices)
            {
                return Some(m);
            }
        }
        self.model.as_ref()
    }
}

/// Fluid state of a cell.
#[derive(Debug, Clone)]
pub struct FluidDef {
    pub lava: bool,
    /// Vanilla `level`: 0 source, 1..=7 flowing (lower as it grows), 8.. falling.
    pub level: u8,
    pub textures: FluidTextures,
}

impl FluidDef {
    /// Height of the fluid column in this cell, `amount / 9` as `FluidState.getOwnHeight`.
    pub fn own_height(&self) -> f64 {
        let amount = if self.level >= 8 { 8 } else { 8 - self.level };
        f64::from(amount) / 9.0
    }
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
    /// Vanilla `view_range` (default 1.0): culled past `view_range * 64`
    /// blocks from the camera (times the client's entity-distance scaling,
    /// assumed 1.0 here). `INFINITY` for non-display entities, which vanilla
    /// culls by their own bounding boxes instead.
    pub view_range: f32,
    pub yaw: f64,
    pub pitch: f64,
    pub tail: Affine3x4, // entity `transformation` + display/context + centering
    pub see_through: bool,
    pub(crate) item_tint: Option<(i32, [u8; 3])>,
    /// What stored data produced it, so an incremental reload drops it with
    /// that data.
    pub(crate) origin: Origin,
}

impl DisplayEntity {
    /// The light column of a beacon, which marks things for players of the map.
    #[cfg(feature = "gpu")]
    pub(crate) fn is_beam(&self) -> bool {
        self.origin == Origin::Beam
    }
}

/// Source of a display entity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Origin {
    #[default]
    None,
    /// A region chunk: block entities, signs, track curves, old-format entities.
    Region(i32, i32),
    /// An entity chunk.
    Entities(i32, i32),
    /// A beacon beam, which reads blocks around the beacon.
    Beam,
}

#[derive(Debug, Default)]
pub struct SectionData {
    pub uniform: u16,
    pub blocks: Option<Blocks>,
    pub sky_light: Option<Nibbles>,
    pub block_light: Option<Nibbles>,
    /// The sky channel holds saved or already computed values; missing data is rebuilt.
    pub sky_saved: bool,
    /// The sky channel was filled by [`WorldScene::compute_lighting`], not read.
    pub(crate) sky_computed: bool,
    /// The block channel was filled by [`WorldScene::compute_lighting`], not read.
    pub(crate) block_computed: bool,
    /// The block channel holds saved or already computed values; missing data is rebuilt.
    pub block_saved: bool,
    /// Biome of the whole section when `biomes` is `None`, else an index into the scene palette.
    pub biome_uniform: u8,
    /// Biomes in 4x4x4 cells, indexed `(y4 << 4) | (z4 << 2) | x4`.
    pub biomes: Option<Box<[u8; 64]>>,
    /// Bit per 4x4x4 brick (`(y4 << 4) | (z4 << 2) | x4`) that a ray must
    /// visit: a block, protruding geometry or a display may be there. Clear
    /// bricks are skipped whole.
    pub bricks: u64,
}

/// A section's light channel, four bits per cell; a section at one level
/// throughout (open sky, solid rock) keeps a single value.
#[derive(Debug, Clone)]
pub enum Nibbles {
    Uniform(u8),
    Full(Box<[u8; 2048]>),
}

impl Nibbles {
    #[inline]
    pub fn get(&self, idx: usize) -> u8 {
        match self {
            Self::Uniform(v) => *v,
            Self::Full(arr) => (arr[idx >> 1] >> ((idx & 1) * 4)) & 0x0f,
        }
    }

    #[inline]
    pub fn set(&mut self, idx: usize, lvl: u8) {
        if let Self::Uniform(v) = *self {
            if v == lvl & 0x0f {
                return;
            }
            *self = Self::Full(Box::new([v | (v << 4); 2048]));
        }
        if let Self::Full(arr) = self {
            let shift = (idx & 1) * 4;
            arr[idx >> 1] = (arr[idx >> 1] & !(0x0f << shift)) | ((lvl & 0x0f) << shift);
        }
    }

    /// Folds a channel at one level throughout into `Uniform`.
    pub fn compact(&mut self) {
        if let Self::Full(arr) = self {
            let first = arr[0];
            if first >> 4 == first & 0x0f && arr.iter().all(|&b| b == first) {
                *self = Self::Uniform(first & 0x0f);
            }
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Uniform(_) => 0,
            Self::Full(_) => 2048,
        }
    }
}

/// Block ids of a section, `(y << 8) | (z << 4) | x`: a byte per cell into
/// a section palette when it has at most 256 ids, else two bytes per cell.
#[derive(Debug, Clone)]
pub enum Blocks {
    Narrow {
        palette: Box<[u16]>,
        cells: Box<[u8; 4096]>,
    },
    Wide(Box<[u16; 4096]>),
}

impl Blocks {
    pub fn pack(ids: Box<[u16; 4096]>) -> Self {
        let mut palette: Vec<u16> = Vec::new();
        let mut cells = Box::new([0u8; 4096]);
        let mut last = (u16::MAX, 0u8);
        for (cell, &id) in cells.iter_mut().zip(ids.iter()) {
            if id != last.0 {
                let at = match palette.iter().position(|&p| p == id) {
                    Some(at) => at,
                    None if palette.len() < 256 => {
                        palette.push(id);
                        palette.len() - 1
                    }
                    None => return Self::Wide(ids),
                };
                last = (id, at as u8);
            }
            *cell = last.1;
        }
        Self::Narrow {
            palette: palette.into_boxed_slice(),
            cells,
        }
    }

    #[inline]
    pub fn get(&self, i: usize) -> u16 {
        match self {
            Self::Narrow { palette, cells } => palette[usize::from(cells[i])],
            Self::Wide(ids) => ids[i],
        }
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = u16> + ExactSizeIterator + '_ {
        (0..4096).map(|i| self.get(i))
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Narrow { palette, .. } => 4096 + palette.len() * 2,
            Self::Wide(_) => 8192,
        }
    }
}

impl SectionData {
    #[inline]
    pub fn block_at(&self, lx: usize, ly: usize, lz: usize) -> u16 {
        match &self.blocks {
            Some(b) => b.get((ly << 8) | (lz << 4) | lx),
            None => self.uniform,
        }
    }

    #[inline]
    pub fn sky_at(&self, idx: usize) -> u8 {
        self.sky_light.as_ref().map_or(0, |n| n.get(idx))
    }

    #[inline]
    pub fn set_sky_at(&mut self, idx: usize, lvl: u8) {
        self.sky_light
            .get_or_insert(Nibbles::Uniform(0))
            .set(idx, lvl);
    }

    #[inline]
    pub fn block_light_at(&self, idx: usize) -> u8 {
        self.block_light.as_ref().map_or(0, |n| n.get(idx))
    }

    #[inline]
    pub fn set_block_light_at(&mut self, idx: usize, lvl: u8) {
        self.block_light
            .get_or_insert(Nibbles::Uniform(0))
            .set(idx, lvl);
    }
}

#[derive(Debug, Default)]
pub struct ChunkData {
    pub sections: FxHashMap<i32, SectionData>,
    pub lights: Vec<(i32, i32, i32, u8)>,
    pub displays: Vec<DisplayEntity>,
    pub(crate) replaced_blocks: FxHashSet<(i32, i32, i32)>,
    pub max_section_y: i32,
    /// Section Ys a ray must walk cell by cell even without blocks: displays
    /// or protruding neighbour geometry reach into them.
    pub(crate) busy_sections: FxHashSet<i32>,
    /// Section Ys without blocks that protruding neighbour geometry reaches.
    pub(crate) overhang_sections: FxHashSet<i32>,
    /// Hash of the stored chunk bytes; 0 when the chunk has no stored terrain.
    pub content: u64,
    /// Hashes per drawn root tag, to report what a save changed.
    pub(crate) content_tags: [u64; 5],
    /// Hash of the stored chunk bytes as read, see [`ContentId::raw`].
    pub(crate) content_raw: u64,
}

impl ChunkData {
    /// Recomputes brick masks and busy sections after the chunk or its
    /// displays changed.
    pub(crate) fn refresh_busy(&mut self) {
        self.busy_sections.clear();
        for de in &self.displays {
            let lo = floor_div16(de.bounds.min_y.floor() as i32);
            let hi = floor_div16(de.bounds.max_y.floor() as i32);
            self.busy_sections.extend(lo..=hi);
        }
        self.busy_sections
            .extend(self.overhang_sections.iter().copied());
    }

    pub(crate) fn refresh_bricks(&mut self, overhang: &OverhangIndex, key: (i32, i32)) {
        self.overhang_sections.clear();
        self.refresh_busy();
        for sec in self.sections.values_mut() {
            sec.bricks = match &sec.blocks {
                None if sec.uniform == 0 => 0,
                None => u64::MAX,
                Some(Blocks::Narrow { palette, cells }) => {
                    if palette.iter().all(|&id| id != 0) {
                        u64::MAX
                    } else {
                        let mut bits = 0u64;
                        for row in 0..256 {
                            let base = ((row >> 6) << 4) | (((row & 15) >> 2) << 2);
                            for bx in 0..4 {
                                let at = row * 16 + bx * 4;
                                if palette[usize::from(cells[at])] != 0
                                    || palette[usize::from(cells[at + 1])] != 0
                                    || palette[usize::from(cells[at + 2])] != 0
                                    || palette[usize::from(cells[at + 3])] != 0
                                {
                                    bits |= 1 << (base | bx);
                                }
                            }
                        }
                        bits
                    }
                }
                Some(Blocks::Wide(arr)) => {
                    let mut bits = 0u64;
                    for row in 0..256 {
                        let base = ((row >> 6) << 4) | (((row & 15) >> 2) << 2);
                        for bx in 0..4 {
                            let at = row * 16 + bx * 4;
                            if arr[at] != 0
                                || arr[at + 1] != 0
                                || arr[at + 2] != 0
                                || arr[at + 3] != 0
                            {
                                bits |= 1 << (base | bx);
                            }
                        }
                    }
                    bits
                }
            };
        }
        if overhang.is_empty() {
            return;
        }
        let (x0, z0) = (key.0 * 16, key.1 * 16);
        for &(x, y, z) in overhang.keys() {
            if x >> 4 != key.0 || z >> 4 != key.1 {
                continue;
            }
            let cy = floor_div16(y);
            match self.sections.get_mut(&cy) {
                Some(sec) => {
                    let (lx, ly, lz) =
                        ((x - x0) as usize, (y - cy * 16) as usize, (z - z0) as usize);
                    sec.bricks |= 1 << (((ly >> 2) << 4) | ((lz >> 2) << 2) | (lx >> 2));
                }
                None => {
                    self.overhang_sections.insert(cy);
                    self.busy_sections.insert(cy);
                }
            }
        }
    }
}

/// Voxels reached by block geometry protruding outside its own cube:
/// voxel -> protruding block positions. The raymarcher tests each voxel's own
/// model only, so without this index overhanging decor (tall doors, wire,
/// teeth) is clipped at the voxel border.
pub type OverhangIndex = FxHashMap<(i32, i32, i32), Vec<(i32, i32, i32)>>;

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EntityWarnings {
    pub skipped_entities: usize,
    pub missing_painting_textures: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub display_limit_exceeded: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub overlay_layers_dropped: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub ignored_custom_model_data: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub unsupported_item_components: usize,
    /// `builtin/entity` item displays (shield without its entity texture,
    /// conduit, modded entity items, ...) with no pack geometry to stand in:
    /// skipped instead of drawn as a centered cube.
    #[serde(skip_serializing_if = "is_zero")]
    pub unresolved_builtin_items: usize,
    /// Displays with `Glowing` + `glow_color_override`: the raytracer draws
    /// no outline (and vanilla ignores glowing on text displays entirely),
    /// so these are counted instead of rendered.
    #[serde(skip_serializing_if = "is_zero")]
    pub ignored_glow_color_override: usize,
    /// Displays with a zero or near-zero scale axis: invisible in game too.
    #[serde(skip_serializing_if = "is_zero")]
    pub degenerate_displays: usize,
    /// Player skulls drawn with the default Steve skin: the `profile` /
    /// `SkullOwner` textures property is base64 JSON holding a texture *URL*,
    /// and the offline worker never fetches URLs, so no offline skin exists.
    #[serde(skip_serializing_if = "is_zero")]
    pub default_player_head_skins: usize,
    /// Beacon beams, conduit shells and moving-piston heads that should be
    /// visible but could not be baked (pack texture/model missing).
    /// Spawner cages still draw through the block model, so unknown spawner
    /// contents alone are not counted.
    #[serde(skip_serializing_if = "is_zero")]
    pub unresolved_special_blocks: usize,
    /// Armor-stand `ArmorItems` / `HandItems` (or 1.21 `equipment`) entries
    /// with no usable armor texture or item model.
    #[serde(skip_serializing_if = "is_zero")]
    pub unresolved_armor_stand_items: usize,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

impl EntityWarnings {
    pub fn is_empty(&self) -> bool {
        self.skipped_entities == 0
            && self.missing_painting_textures == 0
            && self.display_limit_exceeded == 0
            && self.overlay_layers_dropped == 0
            && self.ignored_custom_model_data == 0
            && self.unsupported_item_components == 0
            && self.unresolved_builtin_items == 0
            && self.ignored_glow_color_override == 0
            && self.degenerate_displays == 0
            && self.default_player_head_skins == 0
            && self.unresolved_special_blocks == 0
            && self.unresolved_armor_stand_items == 0
    }
}

/// Light channel of a section.
#[derive(Clone, Copy)]
enum Channel {
    Sky,
    Block,
}

pub struct WorldScene {
    pub entity_warnings: EntityWarnings,
    pub defs: Vec<BlockDef>,
    def_index: FxHashMap<String, u16>,
    /// `fusion:model` block states whose geometry could not be resolved.
    fusion_unresolved: usize,
    fusion_example: Option<String>,
    beacons: Vec<(i32, i32, i32)>,
    display_references: usize,
    display_entities: usize,
    display_text_bytes: usize,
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
    biome_colors: Vec<BiomeColors>,
    biome_index: FxHashMap<String, u8>,
    pub overhang_index: OverhangIndex,
    /// Dense empty-space grid for rays.
    pub(crate) accel: Accel,
    /// Origin stamped on displays pushed now.
    origin: Origin,
    /// Stored-bytes hash of each entity chunk.
    /// [`ContentId::all`] and [`ContentId::raw`] per entity chunk.
    entity_content: FxHashMap<(i32, i32), (u64, u64)>,
    /// Region chunks that hold static track curves.
    curve_chunks: FxHashSet<(i32, i32)>,
    /// Directory package file identity (size, inode, mtime ns) by package
    /// path, so an incremental reload skips unchanged hard-linked regions.
    dir_files: FxHashMap<String, (u64, u64, i64)>,
    /// Region chunks this scene covers when loaded around cameras
    /// ([`Need`]); `None` holds the whole package.
    area: Option<FxHashSet<(i32, i32)>>,
    /// Every region chunk of the package, from the region headers, with
    /// its block extent `[min_x, max_x, min_z, max_z]`; kept with `area`.
    present: FxHashSet<(i32, i32)>,
    extent: Option<[i32; 4]>,

    /// Vanilla-style tint blend radius in columns (`MC_RENDER_BLEND_RADIUS`, default 2).
    blend_radius: u8,
    /// Per-column blended tints, keyed by `(x, z, section_y)`: filled lazily on the
    /// first ray hit so blending costs nothing per ray sample afterwards.
    tint_cache: RwLock<FxHashMap<(i32, i32, i32), BlendedTint>>,
    /// Blockfield static track curves already baked: every chunk a curve crosses
    /// holds a copy of it.
    track_curves_seen: FxHashSet<String>,
}

/// Dense occupancy grid over the loaded chunks: one 4x4x4-brick mask per
/// section and one flag per 64-block cube, so rays skip empty space without
/// hash lookups.
#[derive(Debug, Default)]
pub(crate) struct Accel {
    cx0: i32,
    cy0: i32,
    cz0: i32,
    nx: i32,
    ny: i32,
    nz: i32,
    bricks: Vec<u64>,
    mx0: i32,
    my0: i32,
    mz0: i32,
    mnx: i32,
    mny: i32,
    mnz: i32,
    macros: Vec<bool>,
}

impl Accel {
    pub(crate) fn build(chunks: &FxHashMap<(i32, i32), ChunkData>) -> Self {
        let mut acc = Accel::default();
        if chunks.is_empty() {
            return acc;
        }
        let (mut x0, mut x1, mut z0, mut z1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
        let (mut y0, mut y1) = (i32::MAX, i32::MIN);
        for (&(cx, cz), ch) in chunks {
            x0 = x0.min(cx);
            x1 = x1.max(cx);
            z0 = z0.min(cz);
            z1 = z1.max(cz);
            for &cy in ch.sections.keys().chain(ch.busy_sections.iter()) {
                y0 = y0.min(cy);
                y1 = y1.max(cy);
            }
        }
        if y0 > y1 {
            return acc;
        }
        acc.cx0 = x0;
        acc.cz0 = z0;
        acc.cy0 = y0;
        acc.nx = x1 - x0 + 1;
        acc.nz = z1 - z0 + 1;
        acc.ny = y1 - y0 + 1;
        acc.bricks = vec![0; (acc.nx * acc.ny * acc.nz) as usize];
        acc.mx0 = x0.div_euclid(4);
        acc.my0 = y0.div_euclid(4);
        acc.mz0 = z0.div_euclid(4);
        acc.mnx = x1.div_euclid(4) - acc.mx0 + 1;
        acc.mny = y1.div_euclid(4) - acc.my0 + 1;
        acc.mnz = z1.div_euclid(4) - acc.mz0 + 1;
        acc.macros = vec![false; (acc.mnx * acc.mny * acc.mnz) as usize];
        for (&(cx, cz), ch) in chunks {
            for (&cy, sec) in &ch.sections {
                acc.mark(cx, cy, cz, sec.bricks);
            }
            for &cy in &ch.busy_sections {
                acc.mark(cx, cy, cz, u64::MAX);
            }
        }
        acc
    }

    fn mark(&mut self, cx: i32, cy: i32, cz: i32, bits: u64) {
        let i = ((cy - self.cy0) * self.nz + (cz - self.cz0)) * self.nx + (cx - self.cx0);
        self.bricks[i as usize] |= bits;
        if bits != 0 {
            let m = ((cy.div_euclid(4) - self.my0) * self.mnz + (cz.div_euclid(4) - self.mz0))
                * self.mnx
                + (cx.div_euclid(4) - self.mx0);
            self.macros[m as usize] = true;
        }
    }

    /// Edge in blocks of the aligned empty cube around block `(x, y, z)` that a
    /// ray may jump over whole: 64, 16, 4, or 0 when the cell must be visited.
    #[inline]
    pub(crate) fn empty_span(&self, x: i32, y: i32, z: i32) -> i32 {
        let (mx, my, mz) = (
            x.div_euclid(64) - self.mx0,
            y.div_euclid(64) - self.my0,
            z.div_euclid(64) - self.mz0,
        );
        if mx < 0 || my < 0 || mz < 0 || mx >= self.mnx || my >= self.mny || mz >= self.mnz {
            return 64;
        }
        if !self.macros[((my * self.mnz + mz) * self.mnx + mx) as usize] {
            return 64;
        }
        let (cx, cy, cz) = (x >> 4, y >> 4, z >> 4);
        let (sx, sy, sz) = (cx - self.cx0, cy - self.cy0, cz - self.cz0);
        if sx < 0 || sy < 0 || sz < 0 || sx >= self.nx || sy >= self.ny || sz >= self.nz {
            return 16;
        }
        let bits = self.bricks[((sy * self.nz + sz) * self.nx + sx) as usize];
        if bits == 0 {
            return 16;
        }
        let bit = (((y & 15) >> 2) << 4) | (((z & 15) >> 2) << 2) | ((x & 15) >> 2);
        if bits & (1 << bit) == 0 { 4 } else { 0 }
    }
}

/// Grass/foliage/water tints of one column after neighbour blending.
#[derive(Debug, Clone, Copy)]
struct BlendedTint {
    grass: [f32; 3],
    foliage: [f32; 3],
    water: [f32; 3],
}

impl WorldScene {
    fn new() -> Self {
        Self {
            entity_warnings: EntityWarnings::default(),
            track_curves_seen: FxHashSet::default(),
            defs: vec![BlockDef {
                id: "minecraft:air".to_owned(),
                name: "air".to_owned(),
                model: None,
                fallback_color: Texel::default(),
                opaque: false,
                transparent: true,
                is_water: false,
                is_leaves: false,
                cull_same_neighbor: false,
                light_level: 0,
                fluid: None,
                fluid_only: false,
                solid: false,
                tint_param: 0,
                variants: None,
                first_invisible: false,
                sign: None,
                block_entity_props: None,
            }],
            def_index: FxHashMap::default(),
            fusion_unresolved: 0,
            fusion_example: None,
            beacons: Vec::new(),
            display_references: 0,
            display_entities: 0,
            display_text_bytes: 0,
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
            biome_colors: vec![PLAINS],
            biome_index: FxHashMap::from_iter([("minecraft:plains".to_owned(), 0)]),
            overhang_index: OverhangIndex::default(),
            accel: Accel::default(),
            origin: Origin::None,
            entity_content: FxHashMap::default(),
            curve_chunks: FxHashSet::default(),
            dir_files: FxHashMap::default(),
            area: None,
            present: FxHashSet::default(),
            extent: None,

            blend_radius: blend_radius(),
            tint_cache: RwLock::new(FxHashMap::default()),
        }
    }

    /// Index every block whose baked geometry sticks out of its own cube, so
    /// the raymarcher can test protruding parts from the voxels they reach.
    /// Runs once after all chunks are ingested; skips sections whose palette
    /// holds no overhanging def, and models spanning over 8 voxels per axis.
    /// Brick masks for every chunk; overhang voxels outside any chunk get an
    /// empty chunk so rays still stop there.
    fn refresh_all_bricks(&mut self) {
        self.refresh_bricks_of(None);
    }

    /// Brick masks of `only` (all chunks when `None`); every other chunk only
    /// refreshes the sections its displays make busy.
    fn refresh_bricks_of(&mut self, only: Option<&FxHashSet<(i32, i32)>>) {
        let mut by_chunk: FxHashMap<(i32, i32), OverhangIndex> = FxHashMap::default();
        for (&(x, y, z), refs) in &self.overhang_index {
            by_chunk
                .entry((x >> 4, z >> 4))
                .or_default()
                .insert((x, y, z), refs.clone());
        }
        for key in by_chunk.keys() {
            self.chunks.entry(*key).or_insert_with(|| ChunkData {
                max_section_y: i32::MIN,
                ..ChunkData::default()
            });
        }
        let empty = OverhangIndex::default();
        for (key, ch) in &mut self.chunks {
            if only.is_none_or(|o| o.contains(key)) {
                ch.refresh_bricks(by_chunk.get(key).unwrap_or(&empty), *key);
            } else {
                ch.refresh_busy();
            }
        }
    }

    /// Beacon beams over every recorded beacon; the list stays for reloads.
    fn add_beams(&mut self, assets: &AssetPack) {
        self.origin = Origin::Beam;
        for (x, y, z) in self.beacons.clone() {
            add_beam(self, assets, x, y, z);
        }
        self.origin = Origin::None;
    }

    /// Indexes protruding geometry of all chunks, or only of `only`.
    fn build_overhang_index(&mut self, only: Option<&FxHashSet<(i32, i32)>>) {
        const MAX_SPAN: i32 = 8;
        const MAX_ENTRIES: usize = 512_000;
        let overhanging: Vec<bool> = self
            .defs
            .iter()
            .map(|d| {
                d.model.as_ref().is_some_and(|m| m.overhang().is_some())
                    || d.variants
                        .as_ref()
                        .is_some_and(|v| v.combos.values().any(|m| m.overhang().is_some()))
            })
            .collect();
        if !overhanging.contains(&true) {
            return;
        }
        let mut entries = self.overhang_index.values().map(Vec::len).sum::<usize>();
        'chunks: for (&(ckx, ckz), ch) in self
            .chunks
            .iter()
            .filter(|(key, _)| only.is_none_or(|o| o.contains(key)))
        {
            for (&sy, sec) in &ch.sections {
                let check = |id: u16| overhanging[usize::from(id)];
                let uniform_hit = if sec.blocks.is_none() {
                    Some(check(sec.uniform))
                } else {
                    None
                };
                if uniform_hit == Some(false) {
                    continue;
                }
                // Collect overhanging voxels in this section.
                let mut hits: Vec<(usize, u16)> = Vec::new();
                if let Some(arr) = sec.blocks.as_ref() {
                    for (i, id) in arr.iter().enumerate() {
                        if id != 0 && check(id) {
                            hits.push((i, id));
                        }
                    }
                } else if uniform_hit == Some(true) {
                    // Uniform overhanging section: every voxel protrudes.
                    for i in 0..4096usize {
                        hits.push((i, sec.uniform));
                    }
                }
                if hits.is_empty() {
                    continue;
                }
                for (i, id) in hits {
                    let (lx, ly, lz) = (i & 15, (i >> 8) & 15, (i >> 4) & 15);
                    let (bx, by, bz) = (
                        ckx * 16 + lx as i32,
                        sy * 16 + ly as i32,
                        ckz * 16 + lz as i32,
                    );
                    let Some(model) = self.defs[id as usize].model_at(bx, by, bz) else {
                        continue;
                    };
                    let Some(local) = model.overhang() else {
                        continue;
                    };
                    let (x0, x1) = (
                        (bx as f64 + local.min_x).floor() as i32,
                        (bx as f64 + local.max_x).ceil() as i32,
                    );
                    let (y0, y1) = (
                        (by as f64 + local.min_y).floor() as i32,
                        (by as f64 + local.max_y).ceil() as i32,
                    );
                    let (z0, z1) = (
                        (bz as f64 + local.min_z).floor() as i32,
                        (bz as f64 + local.max_z).ceil() as i32,
                    );
                    if x1 - x0 > MAX_SPAN || y1 - y0 > MAX_SPAN || z1 - z0 > MAX_SPAN {
                        continue;
                    }
                    for oy in y0..y1 {
                        for oz in z0..z1 {
                            for ox in x0..x1 {
                                if ox == bx && oy == by && oz == bz {
                                    continue;
                                }
                                self.overhang_index
                                    .entry((ox, oy, oz))
                                    .or_default()
                                    .push((bx, by, bz));
                                entries += 1;
                                if entries >= MAX_ENTRIES {
                                    self.warn(
                                        "overhang index capped: some protruding decor may clip"
                                            .to_owned(),
                                    );
                                    break 'chunks;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn intern_biome(&mut self, name: &str) -> u8 {
        if let Some(&id) = self.biome_index.get(name) {
            return id;
        }
        let Ok(id) = u8::try_from(self.biome_colors.len()) else {
            return 0;
        };
        self.biome_colors.push(biome_colors(name));
        self.biome_index.insert(name.to_owned(), id);
        id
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
        if matches!(short, "" | "air" | "cave_air" | "void_air") {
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
        // Invisible cells still matter to camera diagnostics and avoidSolid.
        if is_air_or_invisible(short) {
            let id = self.defs.len() as u16;
            self.defs.push(BlockDef {
                id: full_name.to_owned(),
                name: short.to_owned(),
                first_invisible: true,
                ..self.defs[0].clone()
            });
            self.def_index.insert(key, id);
            return id;
        }
        let model = assets.and_then(|ap| ap.resolve_model(full_name, props, &key));
        let variants = assets.and_then(|ap| ap.variant_models(full_name, props, &key));
        if model.as_ref().is_some_and(|m| m.fusion_unresolved)
            || variants
                .as_ref()
                .is_some_and(|v| v.combos.values().any(|m| m.fusion_unresolved))
        {
            self.fusion_unresolved += 1;
            self.fusion_example.get_or_insert_with(|| key.clone());
        }
        // An intentionally empty model (air parent, blank variant) is not a
        // missing model: the block is invisible, never a fallback cube.
        // With weighted variants only choice `0` is empty, the rest still draws.
        let first_invisible = model.as_ref().is_some_and(|m| m.invisible);
        if first_invisible && variants.is_none() {
            self.def_index.insert(key, 0);
            return 0;
        }
        let light_level = model
            .as_ref()
            .map(|m| m.light_level)
            .unwrap_or_else(|| block_light_level(short, props));
        let fluid_block = matches!(short, "water" | "lava");
        let waterlogged = props.get("waterlogged").is_some_and(|v| v == "true")
            || matches!(
                short,
                "seagrass" | "tall_seagrass" | "kelp" | "kelp_plant" | "bubble_column"
            );
        let fluid = (fluid_block || waterlogged)
            .then(|| {
                let lava = short == "lava";
                let level = if fluid_block {
                    props.get("level").and_then(|v| v.parse().ok()).unwrap_or(0)
                } else {
                    0
                };
                assets
                    .and_then(|ap| ap.fluid_textures(lava))
                    .map(|textures| FluidDef {
                        lava,
                        level,
                        textures,
                    })
            })
            .flatten();
        let fluid_only = fluid_block && fluid.is_some();
        let model = if fluid_only { None } else { model };
        let (opaque, transparent, is_water, cull_same_neighbor) = match (&model, &fluid) {
            _ if fluid_only => {
                let water = short == "water";
                (false, water, water, false)
            }
            (Some(m), _) => (
                m.full_opaque || m.occludes,
                m.transparent,
                m.is_water,
                m.cull_same_neighbor,
            ),
            (None, _) => {
                let w = short == "water";
                let g = short.contains("glass") || short == "ice";
                let t = w || is_leaves_name(short) || g;
                (!t, t, w, w || g)
            }
        };
        let solid = !fluid_only && (opaque || (model.is_some() && !transparent));
        let tint_param = match short {
            "redstone_wire" => props.get("power"),
            "melon_stem" | "pumpkin_stem" => props.get("age"),
            _ => None,
        }
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
        let id = self.defs.len() as u16;
        self.defs.push(BlockDef {
            id: full_name.to_owned(),
            name: short.to_owned(),
            model,
            fallback_color: fallback_color_for(short),
            opaque,
            transparent,
            is_water,
            is_leaves: is_leaves_name(short),
            cull_same_neighbor,
            light_level,
            fluid,
            fluid_only,
            solid,
            tint_param,
            variants,
            first_invisible,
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
        let id = self.camera_cell_at(x, y, z);
        if id != 0
            && self.defs[id as usize].first_invisible
            && self.defs[id as usize].variants.is_none()
        {
            0
        } else {
            id
        }
    }

    /// Takes blocks out and gives back what stood there; places without a block are left out.
    #[cfg(feature = "gpu")]
    pub(crate) fn take_blocks(&mut self, cells: &[[i32; 3]]) -> Vec<([i32; 3], u16)> {
        let mut taken = Vec::new();
        for &cell in cells {
            let id = self.camera_cell_at(cell[0], cell[1], cell[2]);
            if id != 0 {
                self.put_block(cell, 0);
                taken.push((cell, id));
            }
        }
        taken
    }

    /// Puts back what [`Self::take_blocks`] gave.
    #[cfg(feature = "gpu")]
    pub(crate) fn put_blocks(&mut self, blocks: &[([i32; 3], u16)]) {
        for &(cell, id) in blocks {
            self.put_block(cell, id);
        }
    }

    /// Lets `look` see the scene as if it had nothing but these blocks of it.
    #[cfg(feature = "gpu")]
    pub(crate) fn alone<R>(
        &mut self,
        blocks: &[([i32; 3], u16)],
        look: impl FnOnce(&Self) -> R,
    ) -> R {
        let all = std::mem::take(&mut self.chunks);
        self.put_blocks(blocks);
        let seen = look(self);
        self.chunks = all;
        seen
    }

    #[cfg(feature = "gpu")]
    fn put_block(&mut self, [x, y, z]: [i32; 3], id: u16) {
        let chunk = self
            .chunks
            .entry((floor_div16(x), floor_div16(z)))
            .or_default();
        let section = chunk.sections.entry(floor_div16(y)).or_default();
        let mut ids: Box<[u16; 4096]> = Box::new([section.uniform; 4096]);
        if let Some(blocks) = &section.blocks {
            ids.iter_mut().zip(blocks.iter()).for_each(|(a, b)| *a = b);
        }
        let [lx, ly, lz] = [x, y, z].map(|v| v.rem_euclid(16) as usize);
        ids[(ly << 8) | (lz << 4) | lx] = id;
        section.blocks = Some(Blocks::pack(ids));
    }

    pub(crate) fn camera_cell_at(&self, x: i32, y: i32, z: i32) -> u16 {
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
        self.is_opaque_at(x, y, z)
    }

    /// Whether the cell is a full opaque block, with one map lookup.
    #[inline]
    pub(crate) fn is_opaque_at(&self, x: i32, y: i32, z: i32) -> bool {
        let Some(ch) = self.chunks.get(&(floor_div16(x), floor_div16(z))) else {
            return false;
        };
        let cy = floor_div16(y);
        let Some(sec) = ch.sections.get(&cy) else {
            return false;
        };
        let id = sec.block_at(
            (x - floor_div16(x) * 16) as usize,
            (y - cy * 16) as usize,
            (z - floor_div16(z) * 16) as usize,
        );
        id != 0 && self.defs[id as usize].opaque && !ch.replaced_blocks.contains(&(x, y, z))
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
        if sec.sky_light.is_none()
            && sec.block_light.is_none()
            && !(sec.sky_saved && sec.block_saved)
        {
            return (0, 0, false);
        }
        let lx = (x - cx * 16) as usize;
        let ly = (y - cy * 16) as usize;
        let lz = (z - cz * 16) as usize;
        let idx = (ly << 8) | (lz << 4) | lx;
        (sec.sky_at(idx), sec.block_light_at(idx), true)
    }

    /// Tint colours of the biome at `(x, y, z)`; unknown chunks read as plains.
    #[inline]
    pub fn biome_at(&self, x: i32, y: i32, z: i32) -> BiomeColors {
        let cx = floor_div16(x);
        let cz = floor_div16(z);
        let id = self
            .chunks
            .get(&(cx, cz))
            .and_then(|ch| ch.sections.get(&floor_div16(y)))
            .map(|sec| match &sec.biomes {
                Some(cells) => {
                    let lx = (x - cx * 16) as usize;
                    let ly = (y - floor_div16(y) * 16) as usize;
                    let lz = (z - cz * 16) as usize;
                    cells[((ly >> 2) << 4) | ((lz >> 2) << 2) | (lx >> 2)]
                }
                None => sec.biome_uniform,
            })
            .unwrap_or(0);
        self.biome_colors
            .get(usize::from(id))
            .copied()
            .unwrap_or(PLAINS)
    }

    /// Dynamic face tint: biome grass/foliage/water at the block (blended over the
    /// neighbour columns, like the client), or the `power`/`age` state value for
    /// redstone/stem faces. `None` keeps the tint baked into the face. The kind
    /// comes from the hit face, so water around a waterlogged block still resolves
    /// to the water tint.
    #[inline]
    pub fn resolve_tint(
        &self,
        kind: crate::assets::TintKind,
        tint_param: u8,
        x: i32,
        y: i32,
        z: i32,
    ) -> Option<[f32; 3]> {
        use crate::assets::TintKind;
        match kind {
            TintKind::Grass => Some(self.blended_tint(x, y, z).grass),
            TintKind::Foliage => Some(self.blended_tint(x, y, z).foliage),
            TintKind::Water => Some(self.blended_tint(x, y, z).water),
            TintKind::Redstone => Some(redstone_color(tint_param)),
            TintKind::Stem => Some(stem_color(tint_param)),
            _ => None,
        }
    }

    /// Column tint averaged over the `(2 * blend_radius + 1)^2` neighbour columns
    /// at the hit height, cached per column so the blend is computed once.
    fn blended_tint(&self, x: i32, y: i32, z: i32) -> BlendedTint {
        let key = (x, z, floor_div16(y));
        if let Ok(cache) = self.tint_cache.read()
            && let Some(&tint) = cache.get(&key)
        {
            return tint;
        }
        let tint = self.compute_blended_tint(x, y, z);
        if let Ok(mut cache) = self.tint_cache.write() {
            cache.insert(key, tint);
        }
        tint
    }

    fn compute_blended_tint(&self, x: i32, y: i32, z: i32) -> BlendedTint {
        let r = i32::from(self.blend_radius);
        let mut acc = [[0.0f32; 3]; 3];
        let mut n = 0.0f32;
        for dx in -r..=r {
            for dz in -r..=r {
                let b = self.biome_at(x + dx, y, z + dz);
                for (slot, c) in acc.iter_mut().zip([b.grass, b.foliage, b.water]) {
                    for (s, v) in slot.iter_mut().zip(c) {
                        *s += v;
                    }
                }
                n += 1.0;
            }
        }
        let mut it = acc.into_iter().map(|slot| slot.map(|s| s / n));
        BlendedTint {
            grass: it.next().unwrap_or_default(),
            foliage: it.next().unwrap_or_default(),
            water: it.next().unwrap_or_default(),
        }
    }

    /// Replaces the hardcoded grass/foliage triplets with the pack's
    /// `textures/colormap/*.png` lookup by vanilla temperature/downfall, when the
    /// pack has the colormaps. Water keeps its per-biome colour (it is not a
    /// colormap in vanilla); without the PNGs the hardcoded triplets stay.
    pub fn apply_biome_colormaps(&mut self, assets: &AssetPack) {
        if assets.grass_map.is_none() && assets.foliage_map.is_none() {
            return;
        }
        let entries: Vec<(String, u8)> = self
            .biome_index
            .iter()
            .map(|(name, &id)| (name.clone(), id))
            .collect();
        for (name, id) in entries {
            let Some(slot) = self.biome_colors.get_mut(usize::from(id)) else {
                continue;
            };
            // Vanilla overrides or modifies these colours instead of reading the colormap.
            if crate::biome::has_fixed_tint(&name) {
                continue;
            }
            let (temperature, downfall) = biome_climate(&name);
            if let Some(map) = &assets.grass_map {
                slot.grass = crate::assets::colormap_color(map, temperature, downfall);
            }
            if let Some(map) = &assets.foliage_map {
                slot.foliage = crate::assets::colormap_color(map, temperature, downfall);
            }
        }
        // Blending caches per-column colours: drop any tints baked before the remap.
        if let Ok(mut cache) = self.tint_cache.write() {
            cache.clear();
        }
    }

    /// Approximate in-memory size of the scene: section voxel/light/biome arrays
    /// plus displays, used as the `SceneCache` byte-budget weight.
    pub fn estimated_bytes(&self) -> u64 {
        let mut bytes = self.defs.len() as u64 * 512 + self.overhang_index.len() as u64 * 64;
        for chunk in self.chunks.values() {
            for section in chunk.sections.values() {
                // 4096 voxel ids plus the optional packed 4-bit light planes and cells.
                bytes += section.blocks.as_ref().map_or(0, Blocks::bytes) as u64;
                for n in [&section.sky_light, &section.block_light]
                    .into_iter()
                    .flatten()
                {
                    bytes += n.bytes() as u64;
                }
                if section.biomes.is_some() {
                    bytes += 64;
                }
            }
            bytes += chunk.displays.len() as u64 * 1024 + chunk.lights.len() as u64 * 16;
        }
        bytes.max(1)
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

    /// True when some section has no saved or computed values in a light channel.
    fn needs_light(&self) -> bool {
        self.chunks
            .values()
            .any(|ch| ch.sections.values().any(|s| !s.sky_saved || !s.block_saved))
    }

    /// Fills missing channels while keeping saved channels available as border sources.
    fn compute_lighting(&mut self) {
        let mut sky_sections = Vec::new();

        // Only chunks with unsaved light need their interior air gaps materialized.
        for (&(cx, cz), ch) in &mut self.chunks {
            if ch.sections.values().all(|s| s.sky_saved && s.block_saved) {
                continue;
            }
            let lo = *ch.sections.keys().min().unwrap();
            for cy in lo..=ch.max_section_y {
                ch.sections.entry(cy).or_default();
            }
            let missing: Vec<_> = ch
                .sections
                .iter()
                .filter_map(|(&cy, sec)| (!sec.sky_saved).then_some(cy))
                .collect();
            let Some(&bottom) = missing.iter().min() else {
                continue;
            };
            Self::fill_sky_columns(ch, &self.defs, bottom);
            sky_sections.extend(missing.into_iter().map(|cy| (cx, cy, cz)));
        }

        let mut sky_q = VecDeque::new();
        let mut opaque_tops = FxHashMap::default();
        for pos in sky_sections {
            let (cx, cy, cz) = pos;
            let sec = &self.chunks[&(cx, cz)].sections[&cy];
            if sec.sky_light.is_none() {
                continue;
            }
            let top = self.sky_seed_top((cx, cz), &mut opaque_tops);
            for ly in 0..=(top - cy * 16).min(15) {
                for lz in 0..16 {
                    for lx in 0..16 {
                        let lvl = sec.sky_at((ly * 256 + lz * 16 + lx) as usize);
                        if lvl <= 1 {
                            continue;
                        }
                        let (x, y, z) = (cx * 16 + lx, cy * 16 + ly, cz * 16 + lz);
                        if LIGHT_DIRS.iter().any(|&(dx, dy, dz)| {
                            let (nx, ny, nz) = (lx + dx, ly + dy, lz + dz);
                            if ((nx | ny | nz) & !15) == 0 {
                                self.sky_accepts(Some(sec), nx, ny, nz, lvl - 1)
                            } else {
                                self.can_spread_sky(x + dx, y + dy, z + dz, lvl - 1)
                            }
                        }) {
                            sky_q.push_back((x, y, z, lvl));
                        }
                    }
                }
            }
        }
        self.seed_saved_borders(&mut sky_q, Channel::Sky, &mut opaque_tops);
        self.propagate(sky_q, Channel::Sky);

        // Pass 2: BlockLight from every emissive block and invisible minecraft:light source
        // in sections without saved block light, plus saved light bleeding across their borders.
        let mut blk_q: VecDeque<(i32, i32, i32, u8)> = VecDeque::with_capacity(8192);
        for (&ck, ch) in &mut self.chunks {
            let (bx, bz) = (ck.0 * 16, ck.1 * 16);
            for &(x, y, z, lvl) in &ch.lights {
                let cy = floor_div16(y);
                let sec = ch.sections.entry(cy).or_default();
                if sec.block_saved {
                    continue;
                }
                let idx = (((y - cy * 16) as usize) << 8)
                    | (((z - bz) as usize) << 4)
                    | ((x - bx) as usize);
                let lvl = lvl.clamp(1, 15);
                if sec.block_light_at(idx) < lvl {
                    sec.set_block_light_at(idx, lvl);
                    blk_q.push_back((x, y, z, lvl));
                }
            }
            for (&sy, sec) in &mut ch.sections {
                if sec.block_saved || (sec.blocks.is_none() && sec.uniform == 0) {
                    continue;
                }
                for idx in 0..4096usize {
                    let id = sec.block_at(idx & 15, idx >> 8, (idx >> 4) & 15);
                    let lvl = self.defs[id as usize].light_level.min(15);
                    if lvl > 0 && sec.block_light_at(idx) < lvl {
                        sec.set_block_light_at(idx, lvl);
                        blk_q.push_back((
                            bx + (idx & 15) as i32,
                            sy * 16 + (idx >> 8) as i32,
                            bz + ((idx >> 4) & 15) as i32,
                            lvl,
                        ));
                    }
                }
            }
        }
        self.seed_saved_borders(&mut blk_q, Channel::Block, &mut opaque_tops);
        self.propagate(blk_q, Channel::Block);

        for ch in self.chunks.values_mut() {
            for sec in ch.sections.values_mut() {
                sec.sky_computed |= !sec.sky_saved;
                sec.block_computed |= !sec.block_saved;
                sec.sky_saved = true;
                sec.block_saved = true;
                for n in [&mut sec.sky_light, &mut sec.block_light]
                    .into_iter()
                    .flatten()
                {
                    n.compact();
                }
            }
        }
        self.has_light = true;
    }

    fn fill_sky_columns(ch: &mut ChunkData, defs: &[BlockDef], bottom: i32) {
        for lz in 0..16 {
            for lx in 0..16 {
                let mut sky = 15u8;
                'column: for cy in (bottom..=ch.max_section_y).rev() {
                    let Some(sec) = ch.sections.get_mut(&cy) else {
                        continue;
                    };
                    for ly in (0..16).rev() {
                        let id = sec.block_at(lx, ly, lz);
                        if id != 0 {
                            let def = &defs[id as usize];
                            if def.opaque {
                                break 'column;
                            }
                            if def.is_water
                                || def.fluid.as_ref().is_some_and(|f| !f.lava)
                                || is_leaves_name(&def.name)
                            {
                                sky = sky.saturating_sub(1);
                            }
                        }
                        if sky == 0 {
                            break 'column;
                        }
                        if !sec.sky_saved {
                            sec.set_sky_at((ly << 8) | (lz << 4) | lx, sky);
                        }
                    }
                }
            }
        }
    }

    // Preserve the sky seed band: the highest opaque cell in this chunk or a horizontal neighbour.
    fn sky_seed_top(
        &self,
        (cx, cz): (i32, i32),
        opaque_tops: &mut FxHashMap<(i32, i32), i32>,
    ) -> i32 {
        [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
            .into_iter()
            .filter_map(|(dx, dz)| {
                let key = (cx + dx, cz + dz);
                if let Some(&top) = opaque_tops.get(&key) {
                    return Some(top);
                }
                let ch = self.chunks.get(&key)?;
                let &bottom = ch.sections.keys().min()?;
                Some(*opaque_tops.entry(key).or_insert_with(|| {
                    for cy in (bottom..=ch.max_section_y).rev() {
                        let Some(sec) = ch.sections.get(&cy) else {
                            continue;
                        };
                        if let Some(blocks) = &sec.blocks {
                            if let Some(idx) =
                                blocks.iter().rposition(|id| self.defs[id as usize].opaque)
                            {
                                return cy * 16 + (idx >> 8) as i32;
                            }
                        } else if self.defs[sec.uniform as usize].opaque {
                            return cy * 16 + 15;
                        }
                    }
                    bottom * 16 - 1
                }))
            })
            .max()
            .unwrap_or(self.min_y - 1)
    }

    fn can_spread_sky(&self, x: i32, y: i32, z: i32, level: u8) -> bool {
        if !(self.min_y..=self.max_y).contains(&y) {
            return false;
        }
        let Some(ch) = self.chunks.get(&(floor_div16(x), floor_div16(z))) else {
            return false;
        };
        self.sky_accepts(ch.sections.get(&floor_div16(y)), x, y, z, level)
    }

    #[inline]
    fn sky_accepts(
        &self,
        section: Option<&SectionData>,
        x: i32,
        y: i32,
        z: i32,
        level: u8,
    ) -> bool {
        section.is_none_or(|sec| {
            let (lx, ly, lz) = ((x & 15) as usize, (y & 15) as usize, (z & 15) as usize);
            !sec.sky_saved
                && sec.sky_at((ly << 8) | (lz << 4) | lx) < level
                && !self.defs[sec.block_at(lx, ly, lz) as usize].opaque
        })
    }

    /// Only saved faces adjacent to missing data can seed propagation.
    fn seed_saved_borders(
        &self,
        queue: &mut VecDeque<(i32, i32, i32, u8)>,
        channel: Channel,
        opaque_tops: &mut FxHashMap<(i32, i32), i32>,
    ) {
        for (&(cx, cz), ch) in &self.chunks {
            let neighbors = LIGHT_DIRS.map(|(dx, _, dz)| self.chunks.get(&(cx + dx, cz + dz)));
            let mut sky_top = None;
            for (&cy, sec) in &ch.sections {
                let saved = match channel {
                    Channel::Sky => sec.sky_saved && sec.sky_light.is_some(),
                    Channel::Block => sec.block_saved && sec.block_light.is_some(),
                };
                if !saved {
                    continue;
                }
                for ((dx, dy, dz), neighbor) in LIGHT_DIRS.into_iter().zip(neighbors) {
                    let Some(neighbor) = neighbor else {
                        continue;
                    };
                    let target_y = (cy + dy) * 16;
                    if target_y > self.max_y || target_y + 15 < self.min_y {
                        continue;
                    }
                    let target = neighbor.sections.get(&(cy + dy));
                    if target.is_some_and(|s| match channel {
                        Channel::Sky => s.sky_saved,
                        Channel::Block => s.block_saved,
                    }) {
                        continue;
                    }
                    let top = match channel {
                        Channel::Sky => {
                            *sky_top.get_or_insert_with(|| self.sky_seed_top((cx, cz), opaque_tops))
                        }
                        Channel::Block => self.max_y + 1,
                    };
                    if cy * 16 > top {
                        continue;
                    }
                    for a in 0..16 {
                        for b in 0..16 {
                            let (lx, ly, lz) = match (dx, dy, dz) {
                                (1, _, _) => (15, a, b),
                                (-1, _, _) => (0, a, b),
                                (_, 1, _) => (a, 15, b),
                                (_, -1, _) => (a, 0, b),
                                (_, _, 1) => (a, b, 15),
                                _ => (a, b, 0),
                            };
                            let y = cy * 16 + ly;
                            if y > top {
                                continue;
                            }
                            let idx = (ly * 256 + lz * 16 + lx) as usize;
                            let lvl = match channel {
                                Channel::Sky => sec.sky_at(idx),
                                Channel::Block => sec.block_light_at(idx),
                            };
                            let (x, z) = (cx * 16 + lx, cz * 16 + lz);
                            if lvl > 1
                                && (matches!(channel, Channel::Block)
                                    || self.sky_accepts(target, lx + dx, ly + dy, lz + dz, lvl - 1))
                            {
                                queue.push_back((x, y, z, lvl));
                            }
                        }
                    }
                }
            }
        }
    }

    /// Breadth-first light spread through non-opaque cells; sections whose channel is
    /// saved are never overwritten.
    fn propagate(&mut self, mut queue: VecDeque<(i32, i32, i32, u8)>, channel: Channel) {
        while let Some((x, y, z, lvl)) = queue.pop_front() {
            if lvl <= 1 {
                continue;
            }
            let next_lvl = lvl - 1;
            for (dx, dy, dz) in LIGHT_DIRS {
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
                let sec = ch.sections.entry(cy).or_default();
                let saved = match channel {
                    Channel::Sky => sec.sky_saved,
                    Channel::Block => sec.block_saved,
                };
                if saved {
                    continue;
                }
                let lx = (nx - cx * 16) as usize;
                let ly = (ny - cy * 16) as usize;
                let lz = (nz - cz * 16) as usize;
                if self.defs[sec.block_at(lx, ly, lz) as usize].opaque {
                    continue;
                }
                let idx = (ly << 8) | (lz << 4) | lx;
                let current = match channel {
                    Channel::Sky => sec.sky_at(idx),
                    Channel::Block => sec.block_light_at(idx),
                };
                if current < next_lvl {
                    match channel {
                        Channel::Sky => sec.set_sky_at(idx, next_lvl),
                        Channel::Block => sec.set_block_light_at(idx, next_lvl),
                    }
                    if next_lvl > 1 {
                        queue.push_back((nx, ny, nz, next_lvl));
                    }
                }
            }
        }
    }
}

/// Loads an Anvil world from either a map package `.zip` or an extracted directory.
pub fn load_world(path: &Path, assets: Option<&AssetPack>) -> Result<WorldScene, String> {
    load_world_for(path, assets, None)
}

/// Horizontal 2D/3D frustum planes for chunk-column culling during lazy loading.
#[derive(Debug, Clone, Copy)]
pub struct NeedFrustum {
    pub eye: [f64; 3],
    pub xz_planes: Option<[[f64; 2]; 3]>,
    pub planes: [[f64; 3]; 5],
    pub plane_count: usize,
}

impl NeedFrustum {
    pub fn from_camera(
        eye: [f64; 3],
        yaw_deg: f64,
        pitch_deg: f64,
        fov_deg: f64,
        aspect: f64,
        avoid_solid: bool,
    ) -> Self {
        let yaw = yaw_deg.to_radians();
        let pitch = pitch_deg.to_radians();
        let cos_p = pitch.cos();
        let f = [-yaw.sin() * cos_p, -pitch.sin(), yaw.cos() * cos_p];
        let r = [-yaw.cos(), 0.0, -yaw.sin()];
        let u = [
            r[1] * f[2] - r[2] * f[1],
            r[2] * f[0] - r[0] * f[2],
            r[0] * f[1] - r[1] * f[0],
        ];
        let hh = (fov_deg.to_radians() * 0.5).tan() * 1.04;
        let hw = hh * aspect;

        let fh = [-yaw.sin(), yaw.cos()];
        let rh = [-yaw.cos(), -yaw.sin()];
        let mut all_forward = true;
        let mut max_tan = 0.0f64;
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                let dx = f[0] + sx * hw * r[0] + sy * hh * u[0];
                let dz = f[2] + sx * hw * r[2] + sy * hh * u[2];
                let df = dx * fh[0] + dz * fh[1];
                let dr = dx * rh[0] + dz * rh[1];
                if df <= 0.05 {
                    all_forward = false;
                } else {
                    max_tan = max_tan.max((dr / df).abs());
                }
            }
        }
        let xz_planes = all_forward.then(|| {
            let k = max_tan * 1.03;
            [
                [-fh[0], -fh[1]],
                [rh[0] - k * fh[0], rh[1] - k * fh[1]],
                [-rh[0] - k * fh[0], -rh[1] - k * fh[1]],
            ]
        });

        let plane = |a: [f64; 3], s: f64, k: f64| std::array::from_fn(|i| s * a[i] - k * f[i]);
        Self {
            eye,
            xz_planes,
            planes: [
                plane(r, 1.0, hw),
                plane(r, -1.0, hw),
                f.map(|v| -v),
                plane(u, 1.0, hh),
                plane(u, -1.0, hh),
            ],
            plane_count: if avoid_solid { 3 } else { 5 },
        }
    }

    #[inline]
    fn sees_chunk(&self, cx: i32, cz: i32) -> bool {
        let min_x = f64::from(cx * 16 - 16);
        let max_x = f64::from(cx * 16 + 32);
        let min_z = f64::from(cz * 16 - 16);
        let max_z = f64::from(cz * 16 + 32);
        if let Some(xz) = self.xz_planes {
            return xz.iter().all(|n| {
                let x = if n[0] > 0.0 { min_x } else { max_x };
                let z = if n[1] > 0.0 { min_z } else { max_z };
                (x - self.eye[0]) * n[0] + (z - self.eye[2]) * n[1] <= 0.0
            });
        }
        let min = [min_x, -64.0, min_z];
        let max = [max_x, 320.0, max_z];
        self.planes[..self.plane_count].iter().all(|n| {
            let mut d = 0.0;
            for i in 0..3 {
                let c = if n[i] > 0.0 { min[i] } else { max[i] };
                d += (c - self.eye[i]) * n[i];
            }
            d <= 0.0
        })
    }
}

/// Cameras a scene must serve: chunks within the render distance of any
/// eye, plus one ring for light, culling and tint blending at the edge.
#[derive(Debug, Clone)]
pub struct Need {
    /// Horizontal eye positions `[x, z]`.
    pub eyes: Vec<[f64; 2]>,
    /// Render distance in blocks.
    pub view: f64,
    /// Optional perspective frustum to cull chunk columns outside the view.
    pub frustum: Option<NeedFrustum>,
}

impl Need {
    /// Present chunks within reach of an eye; the reach grows by the eye's
    /// horizontal gap to `extent`, as [`crate::renderer::view_reach`] does.
    fn wanted(
        &self,
        present: &FxHashSet<(i32, i32)>,
        extent: Option<[i32; 4]>,
    ) -> FxHashSet<(i32, i32)> {
        let reaches: Vec<([f64; 2], f64)> = self
            .eyes
            .iter()
            .map(|&eye| {
                (
                    eye,
                    horizontal_reach(extent, eye[0], eye[1], self.view) + 16.0,
                )
            })
            .collect();
        const NEAR_KEEP_SQ: f64 = 32.0 * 32.0;
        present
            .iter()
            .copied()
            .filter(|&(cx, cz)| {
                reaches.iter().any(|&([x, z], reach)| {
                    let gap = |v: f64, c: i32| {
                        let lo = f64::from(c * 16);
                        (lo - v).max(v - (lo + 16.0)).max(0.0)
                    };
                    let d2 = gap(x, cx).powi(2) + gap(z, cz).powi(2);
                    if d2 > reach * reach {
                        return false;
                    }
                    if d2 <= NEAR_KEEP_SQ {
                        return true;
                    }
                    self.frustum.is_none_or(|f| f.sees_chunk(cx, cz))
                })
            })
            .collect()
    }
}

/// `view` plus the horizontal distance from the eye to the block extent
/// `[min_x, max_x, min_z, max_z]`.
pub(crate) fn horizontal_reach(extent: Option<[i32; 4]>, x: f64, z: f64, view: f64) -> f64 {
    let Some([x0, x1, z0, z1]) = extent else {
        return view;
    };
    let gap = |v: f64, lo: i32, hi: i32| (f64::from(lo) - v).max(v - f64::from(hi + 1)).max(0.0);
    let (gx, gz) = (gap(x, x0, x1), gap(z, z0, z1));
    (gx * gx + gz * gz).sqrt() + view
}

/// [`load_world`] limited to the chunks `need` asks for (zip packages only).
pub fn load_world_for(
    path: &Path,
    assets: Option<&AssetPack>,
    need: Option<&Need>,
) -> Result<WorldScene, String> {
    load_world_for_before(path, assets, need, None)
}

fn load_world_for_before(
    path: &Path,
    assets: Option<&AssetPack>,
    need: Option<&Need>,
    deadline: Option<std::time::Instant>,
) -> Result<WorldScene, String> {
    if path.is_dir() {
        load_world_dir(path, assets, need, deadline)
    } else {
        load_world_zip(path, assets, need, deadline)
    }
}

/// Region and entity files of a package, sorted by name.
fn package_regions(archive: &mut ZipArchive<File>) -> Vec<(String, usize)> {
    let mut entries: Vec<(String, usize)> = (0..archive.len())
        .filter_map(|i| {
            let name = archive.name_for_index(i)?;
            (name.ends_with(".mca") && (is_region_path(name) || is_entity_path(name)))
                .then(|| (name.to_owned(), i))
        })
        .collect();
    entries.sort();
    entries
}

/// Chunks the region headers of a package list, and their block extent.
fn package_index(
    archive: &mut ZipArchive<File>,
    entries: &[(String, usize)],
) -> (FxHashSet<(i32, i32)>, Option<[i32; 4]>) {
    let mut present = FxHashSet::default();
    for (name, idx) in entries {
        if !is_region_path(name) {
            continue;
        }
        let Some((rx, rz)) = parse_region_coords(name) else {
            continue;
        };
        let Ok(header) = archive
            .by_index(*idx)
            .map_err(|e| e.to_string())
            .and_then(|f| read_limited(f.take(4096), 4096))
        else {
            continue;
        };
        if header.len() < 4096 {
            continue;
        }
        for (i, entry) in header.as_chunks::<4>().0.iter().enumerate() {
            if entry != &[0; 4] {
                present.insert((rx * 32 + (i % 32) as i32, rz * 32 + (i / 32) as i32));
            }
        }
    }
    let extent = present
        .iter()
        .fold(None, |acc: Option<[i32; 4]>, &(cx, cz)| {
            let [x0, x1, z0, z1] = acc.unwrap_or([i32::MAX, i32::MIN, i32::MAX, i32::MIN]);
            Some([
                x0.min(cx * 16),
                x1.max(cx * 16 + 15),
                z0.min(cz * 16),
                z1.max(cz * 16 + 15),
            ])
        });
    (present, extent)
}

fn region_of(chunk: (i32, i32)) -> (i32, i32) {
    (chunk.0 >> 5, chunk.1 >> 5)
}

/// Region/entity files of a directory package, sorted by package path.
fn dir_regions(dir: &Path) -> Vec<(String, std::path::PathBuf, bool)> {
    let mut entries = Vec::new();
    for (sub, is_region) in [
        ("world/region", true),
        ("region", true),
        ("world/entities", false),
        ("entities", false),
    ] {
        let directory = dir.join(sub);
        let Ok(list) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in list.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "mca")
                && let Ok(name) = path.strip_prefix(dir)
            {
                entries.push((name.to_string_lossy().replace('\\', "/"), path, is_region));
            }
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
}

type FileStamp = (u64, u64, i64);

fn file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = std::fs::metadata(path).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some((
            meta.len(),
            meta.ino(),
            meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
        ))
    }
    #[cfg(not(unix))]
    {
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos() as i64;
        Some((meta.len(), 0, mtime))
    }
}

fn dir_stamps(files: &[(String, std::path::PathBuf, bool)]) -> FxHashMap<String, FileStamp> {
    files
        .iter()
        .filter_map(|(name, path, _)| file_stamp(path).map(|stamp| (name.clone(), stamp)))
        .collect()
}

fn sort_regions_by_need(files: &mut [(String, std::path::PathBuf, bool)], eyes: &[[f64; 2]]) {
    let Some(&[ex, ez]) = eyes.first() else {
        return;
    };
    files.sort_by_key(|(name, _, is_region)| {
        if !*is_region {
            return i64::MAX;
        }
        let Some((rx, rz)) = parse_region_coords(name) else {
            return i64::MAX;
        };
        let dx = f64::from(rx * 512 + 256) - ex;
        let dz = f64::from(rz * 512 + 256) - ez;
        (dx * dx + dz * dz) as i64
    });
}

fn scan_region_header(present: &mut FxHashSet<(i32, i32)>, name: &str, header: &[u8]) {
    if header.len() < 4096 {
        return;
    }
    let Some((rx, rz)) = parse_region_coords(name) else {
        return;
    };
    for (i, entry) in header.as_chunks::<4>().0.iter().enumerate() {
        if entry != &[0; 4] {
            present.insert((rx * 32 + (i % 32) as i32, rz * 32 + (i / 32) as i32));
        }
    }
}

fn extent_of(present: &FxHashSet<(i32, i32)>) -> Option<[i32; 4]> {
    present
        .iter()
        .fold(None, |acc: Option<[i32; 4]>, &(cx, cz)| {
            let [x0, x1, z0, z1] = acc.unwrap_or([i32::MAX, i32::MIN, i32::MAX, i32::MIN]);
            Some([
                x0.min(cx * 16),
                x1.max(cx * 16 + 15),
                z0.min(cz * 16),
                z1.max(cz * 16 + 15),
            ])
        })
}

fn dir_package_index(
    files: &[(String, std::path::PathBuf, bool)],
) -> (FxHashSet<(i32, i32)>, Option<[i32; 4]>) {
    let mut present = FxHashSet::default();
    for (name, path, is_region) in files {
        if !is_region {
            continue;
        }
        let Ok(file) = File::open(path) else {
            continue;
        };
        let Ok(header) = read_limited(file.take(4096), 4096) else {
            continue;
        };
        scan_region_header(&mut present, name, &header);
    }
    let extent = extent_of(&present);
    (present, extent)
}

fn load_world_zip(
    zip_path: &Path,
    assets: Option<&AssetPack>,
    need: Option<&Need>,
    deadline: Option<std::time::Instant>,
) -> Result<WorldScene, String> {
    let file =
        File::open(zip_path).map_err(|e| format!("open package {}: {e}", zip_path.display()))?;
    let mut archive = ZipArchive::new(file).map_err(|e| format!("invalid package zip: {e}"))?;
    let entries = package_regions(&mut archive);
    let mut wanted = None;
    let mut index = None;
    if let Some(need) = need {
        let (present, extent) = package_index(&mut archive, &entries);
        wanted = Some(need.wanted(&present, extent));
        index = Some((present, extent));
    }
    let regions: Option<FxHashSet<(i32, i32)>> = wanted
        .as_ref()
        .map(|a| a.iter().copied().map(region_of).collect());
    let near_eye = need.and_then(|n| n.eyes.first().copied());

    let mut loader = AnvilLoader::new(assets);
    let mut processed = false;
    for (name, idx) in entries {
        if processed && deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            break;
        }
        if let Some(regions) = &regions
            && !parse_region_coords(&name).is_some_and(|c| regions.contains(&c))
        {
            continue;
        }
        processed = true;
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
        let keep = |cx, cz| wanted.as_ref().is_none_or(|a| a.contains(&(cx, cz)));
        loader.region(
            &name,
            is_region_path(&name),
            raw,
            deadline,
            near_eye,
            external,
            keep,
        );
    }

    let visited = std::mem::take(&mut loader.visited);
    let mut scene = loader.finish()?;
    if let Some((present, extent)) = index {
        scene.area = Some(visited);
        scene.present = present;
        scene.extent = extent;
    }
    Ok(scene)
}

fn load_world_dir(
    dir: &Path,
    assets: Option<&AssetPack>,
    need: Option<&Need>,
    deadline: Option<std::time::Instant>,
) -> Result<WorldScene, String> {
    let mut loader = AnvilLoader::new(assets);
    let mut files = dir_regions(dir);
    if let Some(need) = need {
        sort_regions_by_need(&mut files, &need.eyes);
    }
    let stamps = dir_stamps(&files);
    let mut seen = FxHashMap::default();
    let mut index = None;
    let lazy = need.map(|need| {
        let (present, extent) = dir_package_index(&files);
        (need, present, extent)
    });
    let near_eye = need.and_then(|n| n.eyes.first().copied());
    if let Some((need, present, extent)) = lazy
        && !present.is_empty()
    {
        index = Some((present, extent));
        let wanted = need.wanted(&index.as_ref().unwrap().0, extent);
        let regions: FxHashSet<(i32, i32)> = wanted.iter().copied().map(region_of).collect();
        let mut processed = false;
        for (name, path, is_region) in &files {
            if processed && deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                break;
            }
            if parse_region_coords(name).is_some_and(|c| regions.contains(&c)) {
                processed = true;
                if let Some(stamp) = stamps.get(name) {
                    seen.insert(name.clone(), *stamp);
                }
                let sub = path.parent().unwrap_or(dir);
                let external = |cx, cz| {
                    read_file_limited(&sub.join(format!("c.{cx}.{cz}.mcc")), MAX_EXTERNAL_BYTES)
                };
                let keep = |cx, cz| wanted.contains(&(cx, cz));
                loader.region_file(name, path, *is_region, deadline, near_eye, external, keep);
            }
        }
    } else {
        for (name, path, is_region) in &files {
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                break;
            }
            if let Some(stamp) = stamps.get(name) {
                seen.insert(name.clone(), *stamp);
            }
            let sub = path.parent().unwrap_or(dir);
            let external = |cx, cz| {
                read_file_limited(&sub.join(format!("c.{cx}.{cz}.mcc")), MAX_EXTERNAL_BYTES)
            };
            loader.region_file(
                name,
                path,
                *is_region,
                deadline,
                near_eye,
                external,
                |_, _| true,
            );
        }
    }

    let visited = std::mem::take(&mut loader.visited);
    let mut scene = loader.finish()?;
    scene.dir_files = seen;
    if let Some((present, extent)) = index {
        scene.area = Some(visited);
        scene.present = present;
        scene.extent = extent;
    }
    Ok(scene)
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
    visited: FxHashSet<(i32, i32)>,
}

impl<'a> AnvilLoader<'a> {
    fn new(assets: Option<&'a AssetPack>) -> Self {
        Self {
            assets,
            scene: WorldScene::new(),
            chunks_read: 0,
            visited: FxHashSet::default(),
        }
    }

    fn ingest_chunk(
        &mut self,
        name: &str,
        is_region: bool,
        cx: i32,
        cz: i32,
        content: ContentId,
        root: Result<FxHashMap<String, NbtValue>, String>,
    ) -> bool {
        if is_region {
            self.visited.insert((cx, cz));
        }
        let mut root = match root {
            Ok(root) => root,
            Err(err) => {
                self.scene
                    .warn(format!("{name}, chunk ({cx}, {cz}): {err}"));
                return true;
            }
        };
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
            self.scene.origin = Origin::Region(cx, cz);
            if ingest_region_chunk(&mut self.scene, cx, cz, &mut root, self.assets) {
                self.chunks_read += 1;
            }
            self.scene.origin = Origin::None;
            if let Some(ch) = self.scene.chunks.get_mut(&(cx, cz)) {
                ch.content = content.all;
                ch.content_tags = content.tags;
                ch.content_raw = content.raw;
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
            self.scene.origin = Origin::Entities(cx, cz);
            ingest_entity_chunk(&mut self.scene, &root, self.assets);
            self.scene.origin = Origin::None;
            self.scene
                .entity_content
                .insert((cx, cz), (content.all, content.raw));
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn region_file(
        &mut self,
        name: &str,
        path: &Path,
        is_region: bool,
        deadline: Option<std::time::Instant>,
        near_eye: Option<[f64; 2]>,
        external: impl FnMut(i32, i32) -> Result<Vec<u8>, String>,
        keep: impl FnMut(i32, i32) -> bool,
    ) {
        let Some(coords) = parse_region_coords(name) else {
            self.scene
                .warn(format!("{name}: invalid region coordinates"));
            return;
        };
        let mut budget = NbtBudget::new(MAX_REGION_NBT);
        if let Err(err) = parse_region_file_filtered(
            path,
            coords,
            &mut budget,
            deadline,
            near_eye,
            external,
            keep,
            |_, _, _| true,
            |cx, cz, content, root| self.ingest_chunk(name, is_region, cx, cz, content, root),
        ) {
            self.scene
                .warn(format!("{name}: cannot read region: {err}"));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn region(
        &mut self,
        name: &str,
        is_region: bool,
        raw: Result<Vec<u8>, String>,
        deadline: Option<std::time::Instant>,
        near_eye: Option<[f64; 2]>,
        external: impl FnMut(i32, i32) -> Result<Vec<u8>, String>,
        keep: impl FnMut(i32, i32) -> bool,
    ) {
        let raw = match raw {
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
        parse_region_filtered(
            &raw,
            coords,
            &mut budget,
            deadline,
            near_eye,
            external,
            keep,
            |_, _, _| true,
            |cx, cz, content, root| self.ingest_chunk(name, is_region, cx, cz, content, root),
        );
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
        if !self.scene.has_data {
            self.scene
                .warn("world has no blocks: the image shows only the sky".to_owned());
        }
        if self.scene.has_data {
            if self.scene.needs_light() {
                self.scene.compute_lighting();
            }
            self.scene.has_light = true;
        }
        if let Some(example) = self.scene.fusion_example.take() {
            let count = self.scene.fusion_unresolved;
            self.scene.warn(format!(
                "{count} fusion:model block states have no resolvable model and are not drawn (first: {example})"
            ));
        }
        if let Some(assets) = self.assets {
            self.scene.apply_biome_colormaps(assets);
            // A base can cross a chunk boundary. Resolve it only after all terrain is loaded.
            self.scene.add_beams(assets);
        }
        self.scene.build_overhang_index(None);
        self.scene.refresh_all_bricks();
        self.scene.accel = Accel::build(&self.scene.chunks);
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

/// Biome palette of one section: `(uniform, cells)`. Cells are indexed
/// `(y4 << 4) | (z4 << 2) | x4`; `None` means the whole section is `uniform`.
/// Missing or corrupt data falls back to plains with a warning.
fn parse_section_biomes(
    scene: &mut WorldScene,
    sm: &FxHashMap<String, NbtValue>,
    cx: i32,
    cz: i32,
    sy: i32,
) -> (u8, Option<Box<[u8; 64]>>) {
    const FALLBACK: (u8, Option<Box<[u8; 64]>>) = (0, None);
    let Some(biomes) = sm.get("biomes").and_then(NbtValue::as_compound) else {
        return FALLBACK;
    };
    let Some(palette) = biomes.get("palette").and_then(NbtValue::as_list) else {
        scene.warn(format!(
            "chunk ({cx}, {cz}), section Y={sy}: corrupt biomes: missing palette"
        ));
        return FALLBACK;
    };
    if palette.is_empty() || palette.len() > 64 {
        scene.warn(format!(
            "chunk ({cx}, {cz}), section Y={sy}: corrupt biomes: bad palette length"
        ));
        return FALLBACK;
    }
    let mut ids = [0; 64];
    let ids = &mut ids[..palette.len()];
    for (id, entry) in ids.iter_mut().zip(palette) {
        let Some(name) = entry.as_str() else {
            scene.warn(format!(
                "chunk ({cx}, {cz}), section Y={sy}: corrupt biomes: bad palette entry"
            ));
            return FALLBACK;
        };
        *id = scene.intern_biome(name);
    }
    if ids.len() == 1 {
        return (ids[0], None);
    }
    let Some(data) = biomes.get("data").and_then(NbtValue::as_long_array) else {
        scene.warn(format!(
            "chunk ({cx}, {cz}), section Y={sy}: corrupt biomes: missing packed data"
        ));
        return (ids[0], None);
    };
    // Biome cells use 1-bit minimum packing, unlike block states (4-bit).
    let bits = ((usize::BITS - (ids.len() - 1).leading_zeros()).max(1)) as usize;
    let per = 64 / bits;
    if data.len() != 64usize.div_ceil(per) {
        scene.warn(format!(
            "chunk ({cx}, {cz}), section Y={sy}: corrupt biomes: wrong packed data length"
        ));
        return (ids[0], None);
    }
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut cells = Box::new([0u8; 64]);
    for (i, cell) in cells.iter_mut().enumerate() {
        let v = ((data[i / per] as u64 >> ((i % per) * bits)) & mask) as usize;
        if v >= ids.len() {
            scene.warn(format!(
                "chunk ({cx}, {cz}), section Y={sy}: corrupt biomes: index outside palette"
            ));
            return (ids[0], None);
        }
        *cell = ids[v];
    }
    (0, Some(cells))
}

fn ingest_region_chunk(
    scene: &mut WorldScene,
    cx: i32,
    cz: i32,
    root: &mut FxHashMap<String, NbtValue>,
    assets: Option<&AssetPack>,
) -> bool {
    let mut added_any = false;
    // `isLightOn == 1` means the saved arrays are authoritative: a missing
    // array is level 0, not "recompute me". Read before the mutable borrow below.
    let trusted = root.get("isLightOn").and_then(NbtValue::as_i32) == Some(1);
    let Some(NbtValue::List(secs)) = root.get_mut("sections") else {
        scene.warn(format!("chunk ({cx}, {cz}): missing or invalid sections"));
        return false;
    };

    let mut pending_sections: Vec<(i32, SectionData)> = Vec::new();
    let mut pending_lights: Vec<(i32, i32, i32, u8)> = Vec::new();
    let mut dropped_lights = 0usize;
    let mut unpacked = [0u16; 4096];
    let mut pal_ids = Vec::new();
    let mut invisible_lights = Vec::new();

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
        let mut sky_l = sm
            .get_mut("SkyLight")
            .and_then(NbtValue::take_light_array)
            .map(Nibbles::Full);
        let mut blk_l = sm
            .get_mut("BlockLight")
            .and_then(NbtValue::take_light_array)
            .map(Nibbles::Full);
        for n in [&mut sky_l, &mut blk_l].into_iter().flatten() {
            n.compact();
        }
        let (sky_saved, block_saved) = (sky_l.is_some() || trusted, blk_l.is_some() || trusted);
        if sky_l.is_some() || blk_l.is_some() {
            scene.has_light = true;
        }
        let (biome_uniform, biomes) = parse_section_biomes(scene, sm, cx, cz, sy);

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
            pal_ids.clear();
            invisible_lights.clear();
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
                }
                let id = scene.intern_def(&full_name, &props, assets);
                pal_ids[i] = id;
                if id != 0 {
                    has_non_air = true;
                }
            }

            if !has_non_air && !has_light_block {
                if sky_l.is_some() || blk_l.is_some() || trusted {
                    pending_sections.push((
                        sy,
                        SectionData {
                            uniform: 0,
                            blocks: None,
                            sky_light: sky_l,
                            block_light: blk_l,
                            sky_saved,
                            block_saved,
                            biome_uniform,
                            biomes,
                            bricks: u64::MAX,
                            ..Default::default()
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
                            sky_saved,
                            block_saved,
                            biome_uniform,
                            biomes,
                            bricks: u64::MAX,
                            ..Default::default()
                        },
                    ));
                    added_any = true;
                    scene.update_bounds(cx, sy, cz);
                }
                continue;
            }

            let any_light = has_light_block
                || pal_ids
                    .iter()
                    .any(|&id| id != 0 && scene.defs[id as usize].light_level > 0);
            let (packed, non_empty) = if pal_ids.len() <= 256 {
                let mut cells = Box::new([0u8; 4096]);
                let mut non_empty = false;
                if any_light {
                    for (i, &pi_u16) in unpacked.iter().enumerate() {
                        let pi = pi_u16 as usize;
                        cells[i] = pi as u8;
                        if invisible_lights[pi] > 0 {
                            if pending_lights.len() < MAX_CHUNK_LIGHTS {
                                let (ly, lz, lx) = ((i >> 8) & 15, (i >> 4) & 15, i & 15);
                                pending_lights.push((
                                    cx * 16 + lx as i32,
                                    sy * 16 + ly as i32,
                                    cz * 16 + lz as i32,
                                    invisible_lights[pi],
                                ));
                            } else {
                                dropped_lights += 1;
                            }
                        }
                        let id = pal_ids[pi];
                        if id == 0 {
                            continue;
                        }
                        non_empty = true;
                        let lvl = scene.defs[id as usize].light_level;
                        if lvl > 0 {
                            if pending_lights.len() < MAX_CHUNK_LIGHTS {
                                let (ly, lz, lx) = ((i >> 8) & 15, (i >> 4) & 15, i & 15);
                                pending_lights.push((
                                    cx * 16 + lx as i32,
                                    sy * 16 + ly as i32,
                                    cz * 16 + lz as i32,
                                    lvl,
                                ));
                            } else {
                                dropped_lights += 1;
                            }
                        }
                    }
                } else {
                    let mut seen_non_air = false;
                    for (dst, &pi_u16) in cells.iter_mut().zip(unpacked.iter()) {
                        let pi = pi_u16 as usize;
                        *dst = pi as u8;
                        seen_non_air |= pal_ids[pi] != 0;
                    }
                    non_empty = seen_non_air;
                }
                (
                    non_empty.then(|| Blocks::Narrow {
                        palette: pal_ids.clone().into_boxed_slice(),
                        cells,
                    }),
                    non_empty,
                )
            } else {
                let mut blocks = Box::new([0u16; 4096]);
                let mut non_empty = false;
                for (i, &pi_u16) in unpacked.iter().enumerate() {
                    let pi = pi_u16 as usize;
                    if invisible_lights[pi] > 0 {
                        if pending_lights.len() < MAX_CHUNK_LIGHTS {
                            let (ly, lz, lx) = ((i >> 8) & 15, (i >> 4) & 15, i & 15);
                            pending_lights.push((
                                cx * 16 + lx as i32,
                                sy * 16 + ly as i32,
                                cz * 16 + lz as i32,
                                invisible_lights[pi],
                            ));
                        } else {
                            dropped_lights += 1;
                        }
                    }
                    let id = pal_ids[pi];
                    if id == 0 {
                        continue;
                    }
                    blocks[i] = id;
                    non_empty = true;
                    if any_light {
                        let lvl = scene.defs[id as usize].light_level;
                        if lvl > 0 {
                            if pending_lights.len() < MAX_CHUNK_LIGHTS {
                                let (ly, lz, lx) = ((i >> 8) & 15, (i >> 4) & 15, i & 15);
                                pending_lights.push((
                                    cx * 16 + lx as i32,
                                    sy * 16 + ly as i32,
                                    cz * 16 + lz as i32,
                                    lvl,
                                ));
                            } else {
                                dropped_lights += 1;
                            }
                        }
                    }
                }
                (non_empty.then(|| Blocks::pack(blocks)), non_empty)
            };
            if non_empty {
                pending_sections.push((
                    sy,
                    SectionData {
                        uniform: 0,
                        blocks: packed,
                        sky_light: sky_l,
                        block_light: blk_l,
                        sky_saved,
                        block_saved,
                        biome_uniform,
                        biomes,
                        bricks: u64::MAX,
                        ..Default::default()
                    },
                ));
                added_any = true;
                scene.update_bounds(cx, sy, cz);
            } else if sky_l.is_some() || blk_l.is_some() || trusted {
                pending_sections.push((
                    sy,
                    SectionData {
                        uniform: 0,
                        blocks: None,
                        sky_light: sky_l,
                        block_light: blk_l,
                        sky_saved,
                        block_saved,
                        biome_uniform,
                        biomes,
                        bricks: u64::MAX,
                        ..Default::default()
                    },
                ));
            }
        }
    }

    if dropped_lights > 0 {
        scene.warn(format!(
            "chunk ({cx}, {cz}): {dropped_lights} light sources over the {MAX_CHUNK_LIGHTS}-per-chunk limit were ignored for relighting"
        ));
    }
    if !pending_sections.is_empty() || !pending_lights.is_empty() {
        let ch = scene.chunks.entry((cx, cz)).or_default();
        for (sy, sec) in pending_sections {
            ch.sections.insert(sy, sec);
        }
        ch.lights.extend(pending_lights);
    }
    ingest_block_entities(scene, cx, cz, root, assets);
    if let Some(assets) = assets
        && ingest_track_curves(scene, root, assets)
    {
        scene.curve_chunks.insert((cx, cz));
    }
    ingest_signs(scene, root, assets);
    ingest_entity_chunk(scene, root, assets);
    added_any
}

/// Blockfield Decor static track curves (`fabric:attachments`), see [`crate::track_curves`].
/// Bakes the chunk's curves; true when the chunk holds any.
fn ingest_track_curves(
    scene: &mut WorldScene,
    root: &FxHashMap<String, NbtValue>,
    assets: &AssetPack,
) -> bool {
    let curves = crate::track_curves::parse_chunk(root);
    let any = !curves.is_empty();
    for curve in curves {
        if !scene.track_curves_seen.insert(curve.key()) {
            continue;
        }
        let Some(model) = crate::track_curves::straight_model(assets, &curve.track) else {
            scene.entity_warnings.unresolved_special_blocks += 1;
            continue;
        };
        for index in 0..curve.pieces() {
            let anchor = crate::track_curves::piece_anchor(&curve, index);
            let piece = crate::track_curves::bend_piece(&curve, &model, index, anchor);
            if piece.tris.is_empty() {
                continue;
            }
            if let Some(bounds) = push_display(
                scene,
                &Affine3x4::translation(anchor[0], anchor[1], anchor[2]),
                Affine3x4::IDENTITY,
                Affine3x4::IDENTITY,
                Some(Arc::new(piece)),
                crate::track_curves::FALLBACK,
                None,
                0,
                anchor,
                f32::INFINITY,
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
            }
        }
    }
    any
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
        // Beacon, conduit and moving-piston blocks bake to air/invisible, so
        // their chunk def carries no props: fall back to the entity id.
        let block = &scene.defs[usize::from(scene.block_id_at(x, y, z))];
        let (name, props): (String, BTreeMap<String, String>) = match &block.block_entity_props {
            Some(props) if block_entity::kind(&block.name) == Some(id) => {
                (block.name.clone(), props.clone())
            }
            _ => match block_entity::block_for_entity(id) {
                Some(name) => (name.to_owned(), BTreeMap::new()),
                None => continue,
            },
        };
        if !seen.insert((x, y, z)) {
            continue;
        }
        if name == "beacon" {
            if scene.beacons.len() < MAX_DISPLAY_ENTITIES && (-64..320).contains(&y) {
                scene.beacons.push((x, y, z));
            }
            continue;
        }
        let mut props = props;
        if name == "moving_piston" {
            piston_head_props(scene, x, y, z, tags, &mut props);
        }
        let Some((model, replace)) = block_entity::bake(assets, &name, &props, tags) else {
            // Beacon casings and spawner cages still draw through the block
            // model; conduit shells and piston heads leave nothing behind.
            if block_entity::counts_when_missing(&name) {
                scene.entity_warnings.unresolved_special_blocks += 1;
            }
            continue;
        };
        if block_entity::is_player_head(&name) {
            // Steve is always the fallback: the embedded textures property
            // holds a URL, and the offline worker never fetches URLs.
            scene.entity_warnings.default_player_head_skins += 1;
        }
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
            f32::INFINITY,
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

// Workshop snapshots often store Levels=0 even while the server reports 1.
fn add_beam(scene: &mut WorldScene, assets: &AssetPack, x: i32, y: i32, z: i32) {
    let block = |x, y, z| &scene.defs[scene.block_id_at(x, y, z) as usize];
    for dx in -1..=1 {
        for dz in -1..=1 {
            if !matches!(
                block(x + dx, y - 1, z + dz).name.as_str(),
                "iron_block" | "gold_block" | "emerald_block" | "diamond_block" | "netherite_block"
            ) {
                return;
            }
        }
    }
    let mut color = [1.0; 3];
    let mut filtered = false;
    let mut start = y + 1;
    let mut parts = Vec::new();
    for h in y + 1..320 {
        let def = block(x, h, z);
        if let Some(dye) = def
            .name
            .strip_suffix("_stained_glass")
            .or_else(|| def.name.strip_suffix("_stained_glass_pane"))
        {
            let rgb = dye_rgb(dye).map(|v| f32::from(v) / 255.0);
            if h > start {
                parts.push((start, h, color));
            }
            color = if filtered {
                std::array::from_fn(|i| (color[i] + rgb[i]) * 0.5)
            } else {
                rgb
            };
            filtered = true;
            start = h;
        } else if (def.opaque && def.name != "bedrock") || def.name == "tinted_glass" {
            return;
        }
    }
    parts.push((start, 1024, color));
    let Some(model) = block_entity::beam(assets, y, &parts) else {
        scene.entity_warnings.unresolved_special_blocks += 1;
        return;
    };
    let anchor = [x as f64, y as f64, z as f64];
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
        f32::INFINITY,
        0.,
        0.,
        false,
    ) {
        scene.update_bounds(
            floor_div16(x),
            floor_div16(bounds.max_y as i32),
            floor_div16(z),
        );
    }
}

/// Fill the `piston_head` variant props for a moving piston: facing comes from
/// the block entity, stickiness from the piston base behind it.
fn piston_head_props(
    scene: &WorldScene,
    x: i32,
    y: i32,
    z: i32,
    tags: &FxHashMap<String, NbtValue>,
    props: &mut BTreeMap<String, String>,
) {
    let Some(facing) = block_entity::piston_facing(tags) else {
        return;
    };
    props.insert("facing".to_owned(), facing.to_owned());
    props.insert("short".to_owned(), "false".to_owned());
    let (dx, dy, dz) = match facing {
        "down" => (0, 1, 0),
        "up" => (0, -1, 0),
        "north" => (0, 0, 1),
        "south" => (0, 0, -1),
        "west" => (1, 0, 0),
        _ => (-1, 0, 0),
    };
    let base = scene.block_id_at(x + dx, y + dy, z + dz);
    let sticky = scene.defs[usize::from(base)].name == "sticky_piston";
    props.insert(
        "type".to_owned(),
        if sticky { "sticky" } else { "normal" }.to_owned(),
    );
}

fn ingest_signs(
    scene: &mut WorldScene,
    root: &FxHashMap<String, NbtValue>,
    assets: Option<&AssetPack>,
) {
    let Some(entities) = root.get("block_entities").and_then(NbtValue::as_list) else {
        return;
    };
    let Some(ap) = assets else {
        return;
    };
    let Some(font) = ap.font() else {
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
                let mut extra = FxHashMap::default();
                collect_extra_fonts(&mut extra, ap, raw);
                let fonts = text::FontSet {
                    default: &font,
                    extra: &extra,
                };
                let seed = obfuscation_seed(anchor);
                let baked = text::bake_sign_line(&fonts, raw, width, color, glowing, seed);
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
                tris: Vec::new(),
                invisible: false,
                full_opaque: false,
                occludes: false,
                is_full_cube: false,
                transparent: true,
                is_water: false,
                cull_same_neighbor: false,
                cullface_dirs: 0,
                fusion_unresolved: false,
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
                f32::INFINITY,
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
                    if push_display(
                        scene,
                        &decor.transform,
                        Affine3x4::IDENTITY,
                        Affine3x4::IDENTITY,
                        Some(Arc::new(decor.model)),
                        Texel::default(),
                        None,
                        0,
                        [x, y, z],
                        f32::INFINITY,
                        0.0,
                        0.0,
                        false,
                    )
                    .is_some()
                    {
                        scene.entity_warnings.missing_painting_textures +=
                            usize::from(decor.missing_painting_texture);
                        scene.entity_warnings.unresolved_armor_stand_items +=
                            decor.unresolved_armor_stand_items;
                        continue;
                    }
                }
                scene.entity_warnings.skipped_entities += 1;
                continue;
            }
            if scene.display_entities >= MAX_DISPLAY_ENTITIES
                || scene.display_references >= MAX_DISPLAY_REFERENCES
            {
                scene.entity_warnings.display_limit_exceeded += 1;
                continue;
            }
            scene.display_entities += 1;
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

            if ![px, py, pz].into_iter().all(valid_display_coord) {
                continue;
            }
            let angle =
                |value: &NbtValue| value.as_f64().filter(|v| v.is_finite()).unwrap_or_default();
            let (yaw, pitch) = match em.get("Rotation").and_then(NbtValue::as_list) {
                Some(r) if r.len() == 2 => (angle(&r[0]), angle(&r[1])),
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
            let see_through = kind == "text_display"
                && em
                    .get("see_through")
                    .and_then(NbtValue::as_i32)
                    .unwrap_or(0)
                    != 0;
            // Vanilla culls a display past `view_range * entityDistanceScaling
            // * 64` blocks from the camera (default 1.0); the worker does not
            // know the client's entity-distance slider, so it assumes 1.0.
            let view_range = em
                .get("view_range")
                .and_then(NbtValue::as_f64)
                .filter(|v| v.is_finite())
                .map(|v| (v as f32).max(0.0))
                .unwrap_or(1.0);
            // `shadow_radius`/`shadow_strength` drive a soft blob shadow under
            // the entity in the client; the single-quad bake has no blob
            // pass, so they are intentionally ignored (purely cosmetic).
            let _shadow = (
                em.get("shadow_radius").and_then(NbtValue::as_f64),
                em.get("shadow_strength").and_then(NbtValue::as_f64),
            );
            // `glow_color_override` only matters with the `Glowing` flag, and
            // vanilla ignores glowing on text displays entirely; the
            // raytracer draws no outline for any display, so count it.
            if em
                .get("glow_color_override")
                .and_then(NbtValue::as_i32)
                .is_some_and(|v| v != -1)
                && em.get("Glowing").and_then(NbtValue::as_i32).unwrap_or(0) != 0
            {
                scene.entity_warnings.ignored_glow_color_override += 1;
            }
            let base = entity_base(px, py, pz, yaw, pitch);
            let tail_nbt = parse_transformation_tail(em.get("transformation"));
            // A zero or nearly zero axis has no stable inverse for ray tracing.
            if tail_nbt.invert().is_none_or(|inv| {
                inv.0.as_chunks::<4>().0.iter().any(|row| {
                    let length_sq = row[..3].iter().map(|v| v * v).sum::<f64>();
                    !length_sq.is_finite() || length_sq >= 1e8
                })
            }) {
                scene.entity_warnings.degenerate_displays += 1;
                continue;
            }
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
                    let props = bs
                        .get("Properties")
                        .and_then(NbtValue::as_compound)
                        .map(block_state_properties)
                        .unwrap_or_default();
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
                        view_range,
                        yaw,
                        pitch,
                        false,
                    );
                }
                "item_display" => {
                    let Some(stack) = em.get("item").and_then(NbtValue::as_compound) else {
                        continue;
                    };
                    let Some(id) = stack.get("id").and_then(NbtValue::as_str) else {
                        continue;
                    };
                    if id == "air"
                        || id == "minecraft:air"
                        || stack
                            .get("count")
                            .or_else(|| stack.get("Count"))
                            .and_then(NbtValue::as_i32)
                            .is_some_and(|n| n <= 0)
                    {
                        continue;
                    }
                    let components = stack.get("components").and_then(NbtValue::as_compound);
                    let component = |name| components.and_then(|tags| tags.get(name));
                    let model_id = component("minecraft:item_model").and_then(NbtValue::as_str);
                    // `minecraft:item_model` selects the base model; the last matching
                    // `overrides` entry (custom_model_data, damage, ...) wins like in
                    // the 1.21.1 client, and `builtin/entity` models resolve through
                    // the block-entity geometry where the pack has it.
                    let resolved = assets.map(|ap| ap.resolve_item_stack(id, model_id, stack));
                    let appearance = resolved.as_ref().and_then(|r| r.baked.clone());
                    let state = component("minecraft:block_state")
                        .and_then(NbtValue::as_compound)
                        .map(block_state_properties);
                    let state_model = assets.and_then(|ap| {
                        let props = state.as_ref()?;
                        ap.resolve_model(id, props, &canonical_block_key(id, props))
                    });
                    let item_tint = item_component_tint(id, components);
                    if resolved.as_ref().is_some_and(|r| r.ignored_cmd) {
                        scene.entity_warnings.ignored_custom_model_data += 1;
                    }
                    if resolved
                        .as_ref()
                        .is_some_and(|r| r.builtin_unresolved && state_model.is_none())
                    {
                        scene.entity_warnings.unresolved_builtin_items += 1;
                        continue;
                    }
                    // Like block skulls, item player heads always fall back to
                    // Steve: the `profile` textures property holds a URL the
                    // offline worker never fetches.
                    if short_block_name(id) == "player_head"
                        && resolved.as_ref().is_some_and(|r| r.baked.is_some())
                    {
                        scene.entity_warnings.default_player_head_skins += 1;
                    }
                    let missing_model =
                        model_id.is_some() && appearance.is_none() && state_model.is_none();
                    if missing_model
                        || components.is_some_and(|tags| {
                            tags.keys().any(|key| {
                                matches!(
                                    key.as_str(),
                                    "minecraft:trim"
                                        | "minecraft:profile"
                                        | "minecraft:banner_patterns"
                                        | "minecraft:base_color"
                                        | "minecraft:pot_decorations"
                                        | "minecraft:charged_projectiles"
                                        | "minecraft:map_id"
                                        | "minecraft:enchantment_glint_override"
                                        | "minecraft:damage"
                                )
                            })
                        })
                    {
                        scene.entity_warnings.unsupported_item_components += 1;
                    }
                    let mode = em
                        .get("item_display")
                        .and_then(NbtValue::as_str)
                        .unwrap_or("none");
                    let center = Affine3x4::translation(-0.5, -0.5, -0.5);
                    let extra = appearance.as_ref().map_or(center, |baked| {
                        Affine3x4::from_axis_angle(0.0, 1.0, 0.0, std::f64::consts::PI)
                            .mul(&baked.display_matrix(mode))
                            .mul(&center)
                    });
                    let model = state_model.or_else(|| appearance.map(|baked| baked.model.clone()));
                    push_display(
                        scene,
                        &base,
                        tail_nbt,
                        extra,
                        DisplayModel { model, item_tint },
                        fallback_color_for(short_block_name(id)),
                        brightness_override,
                        billboard,
                        anchor,
                        view_range,
                        yaw,
                        pitch,
                        false,
                    );
                }
                "text_display" => {
                    if scene.display_text_bytes >= MAX_DISPLAY_TEXT_BYTES {
                        scene.entity_warnings.display_limit_exceeded += 1;
                        continue;
                    }
                    let Some((model, bytes, limited)) = bake_text_display(assets, em, anchor)
                    else {
                        continue;
                    };
                    if scene.display_text_bytes + bytes > MAX_DISPLAY_TEXT_BYTES {
                        scene.entity_warnings.display_limit_exceeded += 1;
                        continue;
                    }
                    if push_display(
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
                        view_range,
                        yaw,
                        pitch,
                        see_through,
                    )
                    .is_some()
                    {
                        scene.display_text_bytes += bytes;
                        scene.entity_warnings.display_limit_exceeded += usize::from(limited);
                    }
                }
                _ => {}
            }
        }
    }
}

fn block_state_properties(tags: &FxHashMap<String, NbtValue>) -> BTreeMap<String, String> {
    tags.iter()
        .filter_map(|(key, value)| Some((key.clone(), value.as_str()?.to_owned())))
        .collect()
}

fn item_component_tint(
    id: &str,
    components: Option<&FxHashMap<String, NbtValue>>,
) -> Option<(i32, [u8; 3])> {
    let components = components?;
    let (layer, rgb) = match short_block_name(id) {
        "potion" | "splash_potion" | "lingering_potion" | "tipped_arrow" => {
            let color = components
                .get("minecraft:potion_contents")?
                .as_compound()?
                .get("custom_color")?
                .as_i32()?;
            (0, color)
        }
        "filled_map" => (1, components.get("minecraft:map_color")?.as_i32()?),
        _ => {
            let value = components.get("minecraft:dyed_color")?;
            let rgb = value
                .as_i32()
                .or_else(|| value.as_compound()?.get("rgb")?.as_i32())?;
            (0, rgb)
        }
    };
    Some((layer, [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8]))
}

fn valid_display_coord(value: f64) -> bool {
    (-30_000_000.0..=30_000_000.0).contains(&value)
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
            let scale = |v: &NbtValue| {
                let v = v.as_f64().unwrap_or(1.0);
                if v.abs() <= 1e-4 { 0.0 } else { v }
            };
            (scale(&sc[0]), scale(&sc[1]), scale(&sc[2]))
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

struct DisplayModel {
    model: Option<Arc<BakedModel>>,
    item_tint: Option<(i32, [u8; 3])>,
}

impl From<Option<Arc<BakedModel>>> for DisplayModel {
    fn from(model: Option<Arc<BakedModel>>) -> Self {
        Self {
            model,
            item_tint: None,
        }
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
    display_model: impl Into<DisplayModel>,
    fallback_color: Texel,
    brightness_override: Option<(u8, u8)>,
    billboard: u8,
    anchor: [f64; 3],
    view_range: f32,
    yaw: f64,
    pitch: f64,
    see_through: bool,
) -> Option<Aabb> {
    let DisplayModel { model, item_tint } = display_model.into();
    let tail = tail_nbt.mul(&extra);
    let fwd = base.mul(&tail);
    if !fwd.0.into_iter().all(f64::is_finite) {
        return None;
    }
    let inv = fwd.invert()?;
    let local_bounds = match &model {
        Some(m) if !m.elements.is_empty() || !m.tris.is_empty() => {
            let mut acc: Option<Aabb> = None;
            for e in &m.elements {
                acc = Some(acc.map_or(e.bounds, |a: Aabb| a.union(e.bounds)));
            }
            for t in &m.tris {
                let b = Aabb::new(
                    t.v0[0].min(t.v1[0]).min(t.v2[0]),
                    t.v0[1].min(t.v1[1]).min(t.v2[1]),
                    t.v0[2].min(t.v1[2]).min(t.v2[2]),
                    t.v0[0].max(t.v1[0]).max(t.v2[0]),
                    t.v0[1].max(t.v1[1]).max(t.v2[1]),
                    t.v0[2].max(t.v1[2]).max(t.v2[2]),
                );
                acc = Some(acc.map_or(b, |a: Aabb| a.union(b)));
            }
            acc.unwrap_or(Aabb::UNIT)
        }
        _ => Aabb::UNIT,
    };
    let world_fixed = local_bounds.transform(&fwd);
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
    if ![
        bounds.min_x,
        bounds.min_y,
        bounds.min_z,
        bounds.max_x,
        bounds.max_y,
        bounds.max_z,
    ]
    .into_iter()
    .all(valid_display_coord)
    {
        scene.entity_warnings.display_limit_exceeded += 1;
        return None;
    }
    let c_min_x = floor_div16(bounds.min_x.floor() as i32);
    let c_max_x = floor_div16(bounds.max_x.floor() as i32);
    let c_min_z = floor_div16(bounds.min_z.floor() as i32);
    let c_max_z = floor_div16(bounds.max_z.floor() as i32);
    let covered = i64::from(c_max_x - c_min_x + 1) * i64::from(c_max_z - c_min_z + 1);
    let chunks = || (c_min_z..=c_max_z).flat_map(|z| (c_min_x..=c_max_x).map(move |x| (x, z)));
    // Reserve every bucket before inserting anything so partial geometry never
    // survives on just one side of a full chunk.
    let references = if see_through { 1 } else { covered as usize };
    if covered > MAX_DISPLAY_CHUNKS
        || scene.display_references + references > MAX_DISPLAY_REFERENCES
        || (see_through && scene.overlays.len() >= MAX_DISPLAY_OVERLAYS)
        || (!see_through
            && chunks().any(|key| {
                scene
                    .chunks
                    .get(&key)
                    .is_some_and(|ch| ch.displays.len() >= MAX_DISPLAYS_PER_CHUNK)
            }))
    {
        scene.entity_warnings.display_limit_exceeded += 1;
        return None;
    }

    let de = DisplayEntity {
        bounds,
        inv_mat: inv,
        fwd_rot: Affine3x4::normal_matrix_from_inverse(&inv),
        model,
        fallback_color,
        brightness_override,
        billboard,
        anchor,
        view_range,
        yaw,
        pitch,
        tail,
        see_through,
        item_tint,
        origin: scene.origin,
    };
    if see_through {
        scene.overlays.push(de);
    } else {
        for key in chunks() {
            scene
                .chunks
                .entry(key)
                .or_default()
                .displays
                .push(de.clone());
        }
    }
    scene.display_references += references;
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
    Some(bounds)
}

/// Deterministic `obfuscated` seed from the entity position: the client
/// re-rolls the swap every tick (flicker), the bake keeps one stable frame.
fn obfuscation_seed(anchor: [f64; 3]) -> u64 {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for v in anchor {
        seed ^= v.to_bits().wrapping_mul(0xBF58_476D_1CE4_E5B9);
        seed = seed.wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    seed
}

/// Per-component `"font"` ids used by one text JSON blob, so only the packs
/// the text actually names get loaded (`None` = pack lacks the font, fall
/// back to default at shape time).
fn collect_extra_fonts(into: &mut FxHashMap<String, Arc<FontPack>>, assets: &AssetPack, raw: &str) {
    fn walk(
        into: &mut FxHashMap<String, Arc<FontPack>>,
        assets: &AssetPack,
        val: &serde_json::Value,
    ) {
        match val {
            serde_json::Value::Object(obj) => {
                if let Some(id) = obj.get("font").and_then(|f| f.as_str())
                    && id != "minecraft:default"
                    && id != "default"
                    && !into.contains_key(id)
                {
                    let key = if id.contains(':') {
                        id.to_owned()
                    } else {
                        format!("minecraft:{id}")
                    };
                    if let Some(pack) = assets.font_for(&key) {
                        into.insert(key, pack);
                    }
                }
                for sub in obj.values() {
                    walk(into, assets, sub);
                }
            }
            serde_json::Value::Array(items) => {
                for sub in items {
                    walk(into, assets, sub);
                }
            }
            _ => {}
        }
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) {
        walk(into, assets, &val);
    }
}

/// Rasterizes one front-facing quad so the background blends behind the ink
/// even when both surfaces would lie inside a single ray-traced voxel.
fn bake_text_display(
    assets: Option<&AssetPack>,
    em: &FxHashMap<String, NbtValue>,
    anchor: [f64; 3],
) -> Option<(BakedModel, usize, bool)> {
    let raw = em.get("text").and_then(NbtValue::as_str).unwrap_or("");
    let line_width = em
        .get("line_width")
        .and_then(NbtValue::as_i32)
        .unwrap_or(200) as f32;
    let alignment = em
        .get("alignment")
        .and_then(NbtValue::as_str)
        .unwrap_or("center");
    let bg = if em
        .get("default_background")
        .and_then(NbtValue::as_i32)
        .unwrap_or(0)
        != 0
    {
        0x4000_0000
    } else {
        em.get("background")
            .and_then(NbtValue::as_i32)
            .unwrap_or(0x4000_0000) as u32
    };
    // The signed NBT byte stores the full unsigned opacity range.
    let opacity = em
        .get("text_opacity")
        .and_then(NbtValue::as_i32)
        .unwrap_or(-1) as u8;
    let shadow = em.get("shadow").and_then(NbtValue::as_i32).unwrap_or(0) != 0;
    let assets = assets?;
    let font = assets.font()?;
    let mut extra = FxHashMap::default();
    collect_extra_fonts(&mut extra, assets, raw);
    let fonts = text::FontSet {
        default: &font,
        extra: &extra,
    };
    let baked = text::bake_text(
        &fonts,
        raw,
        line_width,
        alignment,
        opacity,
        shadow,
        obfuscation_seed(anchor),
    );
    let limited = baked.limited;
    let w = baked.width_px;
    let h = baked.height_px;
    let [a, r, g, b] = bg.to_be_bytes();
    let (tex, left, height, uv) = if a == 0 {
        let k = text::OVERSAMPLE as f32;
        let uv = (w * k / baked.tex.w as f32, h * k / baked.tex.h as f32);
        (baked.tex, 1.0 - w / 2.0, h, uv)
    } else {
        let tex = text::with_background(baked, Texel { r, g, b, a });
        let k = text::OVERSAMPLE as f32;
        let uv = ((w + 1.0) * k / tex.w as f32, (h + 1.0) * k / tex.h as f32);
        (tex, -w / 2.0, h + 1.0, uv)
    };
    if !tex.pix.iter().any(|p| p.a > 0) {
        return None;
    }
    let bytes = tex.pix.len() * std::mem::size_of::<Texel>();
    let s = FONT_SCALE;
    let box_aabb = Aabb::new(
        s * f64::from(left),
        0.0,
        -0.0002,
        s * f64::from(w / 2.0 + 1.0),
        s * f64::from(height),
        0.0002,
    );
    let mut faces: [BakedFace; 6] = Default::default();
    faces[FACE_SOUTH] = BakedFace {
        present: true,
        translucent: tex.has_translucent,
        tex: Some(Arc::new(tex)),
        u1: uv.0,
        v1: uv.1,
        shade: false,
        ..Default::default()
    };
    Some((
        BakedModel {
            elements: vec![BakedElement {
                box_aabb,
                faces,
                has_rot: false,
                inv_mat: Affine3x4::IDENTITY,
                fwd_rot: Affine3x4::normal_matrix_from_inverse(&Affine3x4::IDENTITY),
                bounds: box_aabb,
                single_sided: true,
            }],
            tris: Vec::new(),
            invisible: false,
            full_opaque: false,
            occludes: false,
            is_full_cube: false,
            transparent: true,
            is_water: false,
            cull_same_neighbor: false,
            cullface_dirs: 0,
            fusion_unresolved: false,
            light_level: 0,
        },
        bytes,
        limited,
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

/// Default scene byte budget: 1.5 GiB (`MC_RENDER_CACHE_BYTES` overrides).
const DEFAULT_CACHE_BYTES: u64 = 1536 << 20;
/// Idle TTL of a cached world: evicted after this long without a hit
/// (`MC_RENDER_CACHE_TTL_SECS` overrides).
const DEFAULT_CACHE_TTL_SECS: u64 = 600;
/// How long a failed load stays cached so one bad map cannot hot-loop the
/// loader (`MC_RENDER_CACHE_NEG_TTL_SECS` overrides).
const DEFAULT_NEGATIVE_TTL_SECS: u64 = 60;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Tint blend radius in columns (`MC_RENDER_BLEND_RADIUS`, default 2): the client
/// averages biome colours over the `(2 * radius + 1)^2` neighbour columns.
fn blend_radius() -> u8 {
    env_u64("MC_RENDER_BLEND_RADIUS", 2).min(8) as u8
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CacheKey {
    path: PathBuf,
    size: u64,
    modified: Option<SystemTime>,
}

struct CacheEntry {
    key: CacheKey,
    map_id: String,
    scene: Arc<WorldScene>,
    bytes: u64,
    last_used: Instant,
}

struct NegativeEntry {
    key: CacheKey,
    error: String,
    failed_at: Instant,
}

/// Counters and fill level of the [`SceneCache`].
#[derive(Debug, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub load_attempts: u64,
    pub entries: usize,
    pub cached_bytes: u64,
}

/// Scene cache for the persistent worker: worlds keyed by path+size+mtime with
/// an approximate byte budget ([`WorldScene::estimated_bytes`]) and LRU eviction,
/// an idle TTL refreshed on every hit, and a short negative cache so a failed
/// load is not retried (re-read from disk) until the negative TTL lapses.
/// A second shot of the same map is served from memory without touching the disk.
/// Most chunks one incremental reload re-reads; past it a full load is
/// about as fast and simpler.
const MAX_INCREMENTAL_CHUNKS: usize = 512;

/// Most chunks a scene loaded around cameras grows to before the next
/// camera far from them reloads only its own surroundings: about four
/// default render distances, so memory stays bounded on large maps.
const MAX_LAZY_CHUNKS: usize = 1024;

type ChunkRoot = Result<FxHashMap<String, NbtValue>, String>;

type ChunkRead = Vec<((i32, i32), ContentId, ChunkRoot)>;

/// ` (sections 12, entity chunks 3)`: changed chunks per drawn tag, for
/// the reason of a full reload.
fn changed_tags(diff: &FxHashMap<&'static str, usize>) -> String {
    if diff.is_empty() {
        return String::new();
    }
    let mut parts: Vec<_> = diff.iter().map(|(k, v)| (*k, *v)).collect();
    parts.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let parts: Vec<String> = parts.iter().map(|(k, v)| format!("{k} {v}")).collect();
    format!(" ({})", parts.join(", "))
}

impl WorldScene {
    /// Chunks `need` asks for that this scene does not hold yet; `None`
    /// asks for the whole package.
    fn missing(&self, need: Option<&Need>) -> FxHashSet<(i32, i32)> {
        let Some(area) = &self.area else {
            return FxHashSet::default();
        };
        let wanted = match need {
            Some(need) => need.wanted(&self.present, self.extent),
            None => self.present.clone(),
        };
        wanted.into_iter().filter(|k| !area.contains(k)).collect()
    }

    /// Whether chunks `need` reaches are not read yet.
    pub(crate) fn has_missing(&self, need: &Need) -> bool {
        !self.missing(Some(need)).is_empty()
    }

    /// Chunks covered once `missing` is added.
    fn area_len(&self) -> usize {
        self.area.as_ref().map_or(self.chunks.len(), FxHashSet::len)
    }

    /// Horizontal block extent `[min_x, max_x, min_z, max_z]` of the whole
    /// package, also when only part of it is loaded.
    pub(crate) fn horizontal_extent(&self) -> Option<[i32; 4]> {
        self.extent.or_else(|| {
            self.has_data
                .then_some([self.min_x, self.max_x, self.min_z, self.max_z])
        })
    }

    /// Reads the `missing` chunks of the package at `zip_path` into this
    /// scene. `Err` leaves the scene untouched.
    fn extend(
        &mut self,
        zip_path: &Path,
        assets: Option<&AssetPack>,
        missing: &FxHashSet<(i32, i32)>,
        deadline: Option<std::time::Instant>,
    ) -> Result<usize, String> {
        if zip_path.is_dir() {
            let mut files = dir_regions(zip_path);
            if let Some(need_eyes) = missing.iter().next() {
                let eye = [[f64::from(need_eyes.0 * 16), f64::from(need_eyes.1 * 16)]];
                sort_regions_by_need(&mut files, &eye);
            }
            let stamps = dir_stamps(&files);
            let regions: FxHashSet<(i32, i32)> = missing.iter().copied().map(region_of).collect();
            let mut processed_names: Vec<String> = Vec::new();
            let mut region: ChunkRead = Vec::new();
            let mut entities: ChunkRead = Vec::new();
            let mut processed = false;
            for (name, path, is_region) in files {
                if processed && deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    break;
                }
                let Some(coords) = parse_region_coords(&name) else {
                    continue;
                };
                if !regions.contains(&coords) {
                    continue;
                }
                processed = true;
                processed_names.push(name.clone());
                let sub = path.parent().unwrap_or(zip_path);
                let external = |cx, cz| {
                    read_file_limited(&sub.join(format!("c.{cx}.{cz}.mcc")), MAX_EXTERNAL_BYTES)
                };
                let out = if is_region {
                    &mut region
                } else {
                    &mut entities
                };
                let mut budget = NbtBudget::new(MAX_REGION_NBT);
                parse_region_file_filtered(
                    &path,
                    coords,
                    &mut budget,
                    deadline,
                    None,
                    external,
                    |cx, cz| missing.contains(&(cx, cz)),
                    |_, _, _| true,
                    |cx, cz, hash, root| {
                        out.push(((cx, cz), hash, root));
                        true
                    },
                )
                .map_err(|err| format!("{name}: {err}"))?;
            }
            let region_keys: FxHashSet<(i32, i32)> = region.iter().map(|(k, _, _)| *k).collect();
            let entity_keys: FxHashSet<(i32, i32)> = entities.iter().map(|(k, _, _)| *k).collect();
            let read = region_keys.len() + entity_keys.len();
            self.apply_chunks(region, entities, &region_keys, &entity_keys, &[], assets);
            for name in processed_names {
                if let Some(stamp) = stamps.get(&name) {
                    self.dir_files.insert(name, *stamp);
                }
            }
            if let Some(area) = &mut self.area {
                area.extend(
                    region_keys
                        .iter()
                        .copied()
                        .chain(entity_keys.iter().copied()),
                );
            }
            return Ok(read);
        }
        let file = File::open(zip_path).map_err(|e| e.to_string())?;
        let mut archive = ZipArchive::new(file).map_err(|e| e.to_string())?;
        let names = package_regions(&mut archive);
        let regions: FxHashSet<(i32, i32)> = missing.iter().copied().map(region_of).collect();
        let mut region: ChunkRead = Vec::new();
        let mut entities: ChunkRead = Vec::new();
        for (name, idx) in names {
            let Some(coords) = parse_region_coords(&name) else {
                continue;
            };
            if !regions.contains(&coords) {
                continue;
            }
            let raw = archive
                .by_index(idx)
                .map_err(|e| e.to_string())
                .and_then(|f| read_limited(f, MAX_REGION_BYTES))?;
            if raw.is_empty() {
                continue;
            }
            if raw.len() < 8192 {
                return Err(format!("{name}: truncated region header"));
            }
            let (prefix, _) = name.rsplit_once('/').expect("region path has a directory");
            let external = |cx, cz| {
                let path = format!("{prefix}/c.{cx}.{cz}.mcc");
                archive
                    .by_name(&path)
                    .map_err(|err| format!("{path}: {err}"))
                    .and_then(|f| read_limited(f, MAX_EXTERNAL_BYTES))
            };
            let out = if is_region_path(&name) {
                &mut region
            } else {
                &mut entities
            };
            let mut budget = NbtBudget::new(MAX_REGION_NBT);
            parse_region_filtered(
                &raw,
                coords,
                &mut budget,
                deadline,
                None,
                external,
                |cx, cz| missing.contains(&(cx, cz)),
                |_, _, _| true,
                |cx, cz, hash, root| {
                    out.push(((cx, cz), hash, root));
                    true
                },
            );
        }
        let region_keys: FxHashSet<(i32, i32)> = region.iter().map(|(k, _, _)| *k).collect();
        let entity_keys: FxHashSet<(i32, i32)> = entities.iter().map(|(k, _, _)| *k).collect();
        let read = region_keys.len() + entity_keys.len();
        self.apply_chunks(region, entities, &region_keys, &entity_keys, &[], assets);
        if let Some(area) = &mut self.area {
            area.extend(missing.iter().copied());
        }
        Ok(read)
    }

    /// Re-reads only the chunks of the package at `zip_path` whose content
    /// differs from this scene's, in place, within the scene's area. `Err`
    /// leaves the scene untouched and asks for a full load.
    fn reload_changed(
        &mut self,
        zip_path: &Path,
        assets: Option<&AssetPack>,
    ) -> Result<usize, String> {
        if zip_path.is_dir() {
            return self.reload_changed_dir(zip_path, assets);
        }
        let file = File::open(zip_path).map_err(|e| e.to_string())?;
        let mut archive = ZipArchive::new(file).map_err(|e| e.to_string())?;
        let names = package_regions(&mut archive);
        let index = self
            .area
            .is_some()
            .then(|| package_index(&mut archive, &names));
        let area = self.area.as_ref();
        let regions: Option<FxHashSet<(i32, i32)>> =
            area.map(|a| a.iter().copied().map(region_of).collect());
        // Phase 1: hash every stored chunk, decode only the changed ones.
        let mut seen_region = FxHashSet::default();
        let mut seen_entities = FxHashSet::default();
        let mut region: ChunkRead = Vec::new();
        let mut entities: ChunkRead = Vec::new();
        let mut over = false;
        let mut diff: FxHashMap<&'static str, usize> = FxHashMap::default();
        // Re-serialized chunks: new stored bytes, the same content.
        let mut rebytes: Vec<(bool, (i32, i32), u64)> = Vec::new();
        for (name, idx) in names {
            let is_region = is_region_path(&name);
            let coords = parse_region_coords(&name).ok_or("invalid region coordinates")?;
            if regions.as_ref().is_some_and(|r| !r.contains(&coords)) {
                continue;
            }
            let raw = archive
                .by_index(idx)
                .map_err(|e| e.to_string())
                .and_then(|f| read_limited(f, MAX_REGION_BYTES))?;
            if raw.is_empty() {
                continue;
            }
            if raw.len() < 8192 {
                return Err(format!("{name}: truncated region header"));
            }
            let (prefix, _) = name.rsplit_once('/').expect("region path has a directory");
            let external = |cx, cz| {
                let path = format!("{prefix}/c.{cx}.{cz}.mcc");
                archive
                    .by_name(&path)
                    .map_err(|err| format!("{path}: {err}"))
                    .and_then(|f| read_limited(f, MAX_EXTERNAL_BYTES))
            };
            let (seen, out) = if is_region {
                (&mut seen_region, &mut region)
            } else {
                (&mut seen_entities, &mut entities)
            };
            let chunks = &self.chunks;
            let entity_content = &self.entity_content;
            let mut budget = NbtBudget::new(MAX_REGION_NBT);
            parse_region_filtered(
                &raw,
                coords,
                &mut budget,
                None,
                None,
                external,
                |cx, cz| area.is_none_or(|a| a.contains(&(cx, cz))),
                |cx, cz, check| {
                    seen.insert((cx, cz));
                    let id = match check {
                        // Bytes a save did not rewrite hold the same content.
                        Check::Raw(raw) => {
                            let old = if is_region {
                                chunks.get(&(cx, cz)).map_or(0, |c| c.content_raw)
                            } else {
                                entity_content.get(&(cx, cz)).map_or(0, |e| e.1)
                            };
                            return old != raw;
                        }
                        Check::Content(id) => id,
                    };
                    if is_region {
                        let old = chunks.get(&(cx, cz));
                        let changed = old.map_or(0, |c| c.content) != id.all;
                        if !changed {
                            rebytes.push((true, (cx, cz), id.raw));
                        } else {
                            let tags = old.map_or([0; 5], |c| c.content_tags);
                            let old = ContentId {
                                tags,
                                ..ContentId::default()
                            };
                            for name in id.differing(&old) {
                                *diff.entry(name).or_default() += 1;
                            }
                        }
                        changed
                    } else {
                        // A save writes empty entity chunks the package lacked.
                        let changed =
                            entity_content.get(&(cx, cz)).map_or(EMPTY_CONTENT, |e| e.0) != id.all;
                        if !changed {
                            rebytes.push((false, (cx, cz), id.raw));
                        } else {
                            *diff.entry("entity chunks").or_default() += 1;
                        }
                        changed
                    }
                },
                |cx, cz, hash, root| {
                    out.push(((cx, cz), hash, root));
                    over |= out.len() > MAX_INCREMENTAL_CHUNKS;
                    !over
                },
            );
            if over {
                return Err(format!(
                    "over {MAX_INCREMENTAL_CHUNKS} changed chunks{}",
                    changed_tags(&diff)
                ));
            }
        }
        for (is_region, key, raw) in rebytes {
            if is_region {
                if let Some(ch) = self.chunks.get_mut(&key) {
                    ch.content_raw = raw;
                }
            } else if let Some(e) = self.entity_content.get_mut(&key) {
                e.1 = raw;
            }
        }
        let gone_region: Vec<(i32, i32)> = self
            .chunks
            .iter()
            .filter(|(k, c)| c.content != 0 && !seen_region.contains(*k))
            .map(|(k, _)| *k)
            .collect();
        let gone_entities: Vec<(i32, i32)> = self
            .entity_content
            .keys()
            .filter(|k| !seen_entities.contains(*k))
            .copied()
            .collect();
        let region_keys: FxHashSet<(i32, i32)> = region
            .iter()
            .map(|(k, _, _)| *k)
            .chain(gone_region.iter().copied())
            .collect();
        let entity_keys: FxHashSet<(i32, i32)> = entities
            .iter()
            .map(|(k, _, _)| *k)
            .chain(gone_entities.iter().copied())
            .collect();
        if region_keys.len() + entity_keys.len() > MAX_INCREMENTAL_CHUNKS {
            return Err(format!(
                "{} changed chunks (limit {MAX_INCREMENTAL_CHUNKS}){}",
                region_keys.len() + entity_keys.len(),
                changed_tags(&diff)
            ));
        }
        // Curves are deduplicated across the chunks they cross.
        if region_keys.iter().any(|k| self.curve_chunks.contains(k))
            || region.iter().any(|(_, _, root)| {
                root.as_ref()
                    .is_ok_and(|r| !crate::track_curves::parse_chunk(r).is_empty())
            })
        {
            return Err("changed chunks hold track curves".into());
        }

        // Phase 2: swap the changed chunks in place; nothing fails from here.
        if let Some((present, extent)) = index {
            self.present = present;
            self.extent = extent;
        }
        let changed = region_keys.len() + entity_keys.len();
        if changed == 0 {
            return Ok(0);
        }
        self.apply_chunks(
            region,
            entities,
            &region_keys,
            &entity_keys,
            &gone_entities,
            assets,
        );
        Ok(changed)
    }

    /// Incremental reload of an extracted directory package (same content
    /// identity and in-place chunk replacement as the ZIP path).
    fn reload_changed_dir(
        &mut self,
        dir: &Path,
        assets: Option<&AssetPack>,
    ) -> Result<usize, String> {
        let files = dir_regions(dir);
        let stamps = dir_stamps(&files);
        let index = self.area.is_some().then(|| dir_package_index(&files));
        let area = self.area.as_ref();
        let regions: Option<FxHashSet<(i32, i32)>> =
            area.map(|a| a.iter().copied().map(region_of).collect());
        let mut seen_region = FxHashSet::default();
        let mut seen_entities = FxHashSet::default();
        let mut region: ChunkRead = Vec::new();
        let mut entities: ChunkRead = Vec::new();
        let mut over = false;
        let mut diff: FxHashMap<&'static str, usize> = FxHashMap::default();
        let mut rebytes: Vec<(bool, (i32, i32), u64)> = Vec::new();
        let mut skipped_regions: FxHashSet<(i32, i32)> = FxHashSet::default();
        let mut skipped_entities: FxHashSet<(i32, i32)> = FxHashSet::default();
        for (name, path, is_region) in files {
            let coords = parse_region_coords(&name).ok_or("invalid region coordinates")?;
            if regions.as_ref().is_some_and(|r| !r.contains(&coords)) {
                continue;
            }
            if self.dir_files.get(&name) == stamps.get(&name) {
                let seen = if is_region {
                    &mut skipped_regions
                } else {
                    &mut skipped_entities
                };
                seen.insert(coords);
                continue;
            }
            let sub = path.parent().unwrap_or(dir);
            let external = |cx, cz| {
                read_file_limited(&sub.join(format!("c.{cx}.{cz}.mcc")), MAX_EXTERNAL_BYTES)
            };
            let (seen, out) = if is_region {
                (&mut seen_region, &mut region)
            } else {
                (&mut seen_entities, &mut entities)
            };
            let chunks = &self.chunks;
            let entity_content = &self.entity_content;
            let mut budget = NbtBudget::new(MAX_REGION_NBT);
            parse_region_file_filtered(
                &path,
                coords,
                &mut budget,
                None,
                None,
                external,
                |cx, cz| area.is_none_or(|a| a.contains(&(cx, cz))),
                |cx, cz, check| {
                    seen.insert((cx, cz));
                    let id = match check {
                        Check::Raw(raw) => {
                            let old = if is_region {
                                chunks.get(&(cx, cz)).map_or(0, |c| c.content_raw)
                            } else {
                                entity_content.get(&(cx, cz)).map_or(0, |e| e.1)
                            };
                            return old != raw;
                        }
                        Check::Content(id) => id,
                    };
                    if is_region {
                        let old = chunks.get(&(cx, cz));
                        let changed = old.map_or(0, |c| c.content) != id.all;
                        if !changed {
                            rebytes.push((true, (cx, cz), id.raw));
                        } else {
                            let tags = old.map_or([0; 5], |c| c.content_tags);
                            let old = ContentId {
                                tags,
                                ..ContentId::default()
                            };
                            for name in id.differing(&old) {
                                *diff.entry(name).or_default() += 1;
                            }
                        }
                        changed
                    } else {
                        let changed =
                            entity_content.get(&(cx, cz)).map_or(EMPTY_CONTENT, |e| e.0) != id.all;
                        if !changed {
                            rebytes.push((false, (cx, cz), id.raw));
                        } else {
                            *diff.entry("entity chunks").or_default() += 1;
                        }
                        changed
                    }
                },
                |cx, cz, hash, root| {
                    out.push(((cx, cz), hash, root));
                    over |= out.len() > MAX_INCREMENTAL_CHUNKS;
                    !over
                },
            )
            .map_err(|err| format!("{name}: {err}"))?;
            if over {
                return Err(format!(
                    "over {MAX_INCREMENTAL_CHUNKS} changed chunks{}",
                    changed_tags(&diff)
                ));
            }
        }
        for (is_region, key, raw) in rebytes {
            if is_region {
                if let Some(ch) = self.chunks.get_mut(&key) {
                    ch.content_raw = raw;
                }
            } else if let Some(e) = self.entity_content.get_mut(&key) {
                e.1 = raw;
            }
        }
        let gone_region: Vec<(i32, i32)> = self
            .chunks
            .iter()
            .filter(|(k, c)| {
                c.content != 0
                    && !seen_region.contains(*k)
                    && !skipped_regions.contains(&region_of(**k))
            })
            .map(|(k, _)| *k)
            .collect();
        let gone_entities: Vec<(i32, i32)> = self
            .entity_content
            .keys()
            .filter(|k| !seen_entities.contains(*k) && !skipped_entities.contains(&region_of(**k)))
            .copied()
            .collect();
        let region_keys: FxHashSet<(i32, i32)> = region
            .iter()
            .map(|(k, _, _)| *k)
            .chain(gone_region.iter().copied())
            .collect();
        let entity_keys: FxHashSet<(i32, i32)> = entities
            .iter()
            .map(|(k, _, _)| *k)
            .chain(gone_entities.iter().copied())
            .collect();
        if region_keys.len() + entity_keys.len() > MAX_INCREMENTAL_CHUNKS {
            return Err(format!(
                "{} changed chunks (limit {MAX_INCREMENTAL_CHUNKS}){}",
                region_keys.len() + entity_keys.len(),
                changed_tags(&diff)
            ));
        }
        if region_keys.iter().any(|k| self.curve_chunks.contains(k))
            || region.iter().any(|(_, _, root)| {
                root.as_ref()
                    .is_ok_and(|r| !crate::track_curves::parse_chunk(r).is_empty())
            })
        {
            return Err("changed chunks hold track curves".into());
        }
        if let Some((present, extent)) = index {
            self.present = present;
            self.extent = extent;
        }
        let changed = region_keys.len() + entity_keys.len();
        if changed == 0 {
            return Ok(0);
        }
        self.apply_chunks(
            region,
            entities,
            &region_keys,
            &entity_keys,
            &gone_entities,
            assets,
        );
        self.dir_files = stamps;
        Ok(changed)
    }

    /// Replaces the `region_keys` and `entity_keys` chunks with the decoded
    /// `region` and `entities` (a key without data empties the chunk), then
    /// relights and reindexes around them.
    fn apply_chunks(
        &mut self,
        region: ChunkRead,
        entities: ChunkRead,
        region_keys: &FxHashSet<(i32, i32)>,
        entity_keys: &FxHashSet<(i32, i32)>,
        gone_entities: &[(i32, i32)],
        assets: Option<&AssetPack>,
    ) {
        if region_keys.is_empty() && entity_keys.is_empty() {
            return;
        }
        let stale = |o: Origin| match o {
            Origin::Region(x, z) => region_keys.contains(&(x, z)),
            Origin::Entities(x, z) => entity_keys.contains(&(x, z)),
            Origin::Beam => !region_keys.is_empty(),
            Origin::None => false,
        };
        for ch in self.chunks.values_mut() {
            ch.displays.retain(|d| !stale(d.origin));
        }
        self.overlays.retain(|d| !stale(d.origin));
        for key in region_keys {
            if let Some(ch) = self.chunks.get_mut(key) {
                ch.sections.clear();
                ch.lights.clear();
                ch.replaced_blocks.clear();
                ch.content = 0;
                ch.content_tags = [0; 5];
                ch.content_raw = 0;
            }
        }
        if !region_keys.is_empty() {
            self.beacons
                .retain(|&(x, _, z)| !region_keys.contains(&(floor_div16(x), floor_div16(z))));
        }
        for ((cx, cz), hash, root) in region {
            match root {
                Ok(mut root) => {
                    self.origin = Origin::Region(cx, cz);
                    ingest_region_chunk(self, cx, cz, &mut root, assets);
                    self.origin = Origin::None;
                }
                Err(err) => self.warn(format!("chunk ({cx}, {cz}): {err}")),
            }
            let ch = self.chunks.entry((cx, cz)).or_default();
            ch.content = hash.all;
            ch.content_tags = hash.tags;
            ch.content_raw = hash.raw;
        }
        for key in gone_entities {
            self.entity_content.remove(key);
        }
        for ((cx, cz), hash, root) in entities {
            match root {
                Ok(root) => {
                    self.origin = Origin::Entities(cx, cz);
                    ingest_entity_chunk(self, &root, assets);
                    self.origin = Origin::None;
                }
                Err(err) => self.warn(format!("entity chunk ({cx}, {cz}): {err}")),
            }
            self.entity_content.insert((cx, cz), (hash.all, hash.raw));
        }
        // Protruding geometry and computed light reach one chunk around.
        let near: FxHashSet<(i32, i32)> = region_keys
            .iter()
            .flat_map(|&(x, z)| {
                (-1..=1).flat_map(move |dx| (-1..=1).map(move |dz| (x + dx, z + dz)))
            })
            .collect();
        for key in region_keys {
            if let Some(ch) = self.chunks.get_mut(key) {
                ch.max_section_y = ch.sections.keys().copied().max().unwrap_or(i32::MIN);
            }
        }
        for key in &near {
            let Some(ch) = self.chunks.get_mut(key) else {
                continue;
            };
            for sec in ch.sections.values_mut() {
                if sec.sky_computed {
                    (sec.sky_light, sec.sky_saved, sec.sky_computed) = (None, false, false);
                }
                if sec.block_computed {
                    (sec.block_light, sec.block_saved, sec.block_computed) = (None, false, false);
                }
            }
        }
        if self.needs_light() {
            self.compute_lighting();
        }
        self.has_light |= self.has_data;
        if let Ok(mut cache) = self.tint_cache.write() {
            cache.clear();
        }
        if let Some(assets) = assets {
            self.apply_biome_colormaps(assets);
            if !region_keys.is_empty() {
                self.add_beams(assets);
            }
        }
        self.display_references = self.overlays.len()
            + self
                .chunks
                .values()
                .map(|c| c.displays.len())
                .sum::<usize>();
        self.overhang_index.retain(|_, refs| {
            refs.retain(|&(x, _, z)| !region_keys.contains(&(floor_div16(x), floor_div16(z))));
            !refs.is_empty()
        });
        self.build_overhang_index(Some(region_keys));
        self.refresh_bricks_of(Some(&near));
        self.accel = Accel::build(&self.chunks);
    }
}

/// How [`SceneCache::get_for_map`] produced a scene.
#[derive(Debug, Clone)]
pub struct SceneSource {
    /// `hit`, `incremental` or `full`.
    pub kind: &'static str,
    /// Chunks re-read by an incremental load.
    pub changed: Option<usize>,
    /// Why a cached scene of the same map could not be updated in place.
    pub fallback: Option<String>,
}

pub struct SceneCache {
    entries: Mutex<Vec<CacheEntry>>,
    negative: Mutex<Vec<NegativeEntry>>,
    max_bytes: u64,
    ttl: Duration,
    negative_ttl: Duration,
    hits: AtomicU64,
    misses: AtomicU64,
    load_attempts: AtomicU64,
}

impl Default for SceneCache {
    fn default() -> Self {
        Self::with_limits(
            env_u64("MC_RENDER_CACHE_BYTES", DEFAULT_CACHE_BYTES),
            Duration::from_secs(env_u64("MC_RENDER_CACHE_TTL_SECS", DEFAULT_CACHE_TTL_SECS)),
            Duration::from_secs(env_u64(
                "MC_RENDER_CACHE_NEG_TTL_SECS",
                DEFAULT_NEGATIVE_TTL_SECS,
            )),
        )
    }
}

impl SceneCache {
    /// Cache with explicit limits (tests and embeddings); [`SceneCache::default`]
    /// reads the same limits from the environment.
    pub fn with_limits(max_bytes: u64, ttl: Duration, negative_ttl: Duration) -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
            negative: Mutex::new(Vec::new()),
            max_bytes,
            ttl,
            negative_ttl,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            load_attempts: AtomicU64::new(0),
        }
    }

    /// Current counters and fill level.
    pub fn stats(&self) -> CacheStats {
        let (entries, cached_bytes) = self
            .entries
            .lock()
            .map(|guard| (guard.len(), guard.iter().map(|e| e.bytes).sum()))
            .unwrap_or_default();
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            load_attempts: self.load_attempts.load(Ordering::Relaxed),
            entries,
            cached_bytes,
        }
    }

    pub fn get(&self, path: &Path, assets: Option<&AssetPack>) -> Result<Arc<WorldScene>, String> {
        self.get_for_map(path, "", assets, None)
            .map(|(scene, _)| scene)
    }

    /// Like [`SceneCache::get`], and says how the scene was obtained.
    /// `need` limits a zip package to the chunks around its cameras; a
    /// cached scene missing some of them reads them in place.
    pub fn get_for_map(
        &self,
        path: &Path,
        map_id: &str,
        assets: Option<&AssetPack>,
        need: Option<&Need>,
    ) -> Result<(Arc<WorldScene>, SceneSource), String> {
        self.get_for_map_before(path, map_id, assets, need, None)
    }

    /// Like [`SceneCache::get_for_map`]; a directory package stops reading
    /// regions once `deadline` passes and leaves the rest for the next shot.
    pub fn get_for_map_before(
        &self,
        path: &Path,
        map_id: &str,
        assets: Option<&AssetPack>,
        need: Option<&Need>,
        deadline: Option<std::time::Instant>,
    ) -> Result<(Arc<WorldScene>, SceneSource), String> {
        let mut full = SceneSource {
            kind: "full",
            changed: None,
            fallback: None,
        };
        let hit = SceneSource {
            kind: "hit",
            changed: None,
            fallback: None,
        };
        let extended = |changed| SceneSource {
            kind: "extended",
            changed: Some(changed),
            fallback: None,
        };
        let abs = std::fs::canonicalize(path)
            .map_err(|e| format!("package path {}: {e}", path.display()))?;
        let meta =
            std::fs::metadata(&abs).map_err(|e| format!("package stat {}: {e}", abs.display()))?;
        let key = CacheKey {
            path: abs.clone(),
            size: meta.len(),
            modified: meta.modified().ok(),
        };
        let now = Instant::now();

        if let Ok(mut guard) = self.entries.lock()
            && let Some(pos) = guard.iter().position(|e| e.key == key)
        {
            if now.duration_since(guard[pos].last_used) <= self.ttl {
                let mut entry = guard.remove(pos);
                entry.last_used = now;
                let missing = entry.scene.missing(need);
                if missing.is_empty() {
                    let scene = entry.scene.clone();
                    guard.push(entry);
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok((scene, hit));
                }
                drop(guard);
                let grown = entry.scene.area_len() + missing.len();
                if grown <= MAX_LAZY_CHUNKS || need.is_none() {
                    match Arc::try_unwrap(entry.scene) {
                        Ok(mut scene) => match scene.extend(&abs, assets, &missing, deadline) {
                            Ok(read) => {
                                self.hits.fetch_add(1, Ordering::Relaxed);
                                let scene = Arc::new(scene);
                                self.insert(key.clone(), map_id, scene.clone());
                                return Ok((scene, extended(read)));
                            }
                            Err(reason) => full.fallback = Some(reason),
                        },
                        Err(scene) => self.put_back(entry.key, entry.map_id, scene),
                    }
                }
                // Too far from the chunks held, or held elsewhere: load
                // only what these cameras need.
            } else {
                guard.remove(pos);
            }
        }

        if let Ok(mut guard) = self.negative.lock()
            && let Some(pos) = guard.iter().position(|e| e.key == key)
        {
            if now.duration_since(guard[pos].failed_at) <= self.negative_ttl {
                return Err(guard[pos].error.clone());
            }
            guard.remove(pos);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);

        self.load_attempts.fetch_add(1, Ordering::Relaxed);
        match self.reload_previous(&abs, map_id, assets) {
            Ok(Some((mut scene, mut changed))) => 'reloaded: {
                let missing = scene.missing(need);
                if !missing.is_empty() {
                    match scene.extend(&abs, assets, &missing, deadline) {
                        Ok(read) => changed += read,
                        Err(reason) => {
                            full.fallback = Some(reason);
                            break 'reloaded;
                        }
                    }
                }
                let scene = Arc::new(scene);
                self.insert(key, map_id, scene.clone());
                return Ok((
                    scene,
                    SceneSource {
                        kind: "incremental",
                        changed: Some(changed),
                        fallback: None,
                    },
                ));
            }
            Ok(None) => {}
            Err(reason) => full.fallback = Some(reason),
        }
        match load_world_for_before(&abs, assets, need, deadline) {
            Ok(scene) => {
                let scene = Arc::new(scene);
                self.insert(key, map_id, scene.clone());
                Ok((scene, full))
            }
            Err(err) => {
                if let Ok(mut guard) = self.negative.lock() {
                    if let Some(pos) = guard.iter().position(|e| e.key == key) {
                        guard.remove(pos);
                    }
                    guard.push(NegativeEntry {
                        key,
                        error: err.clone(),
                        failed_at: Instant::now(),
                    });
                }
                Err(err)
            }
        }
    }

    /// The newest cached scene of `map_id`, updated in place to the package
    /// at `abs`. Only a scene nobody else holds can change in place; it
    /// leaves the cache under its old key either way.
    fn reload_previous(
        &self,
        abs: &Path,
        map_id: &str,
        assets: Option<&AssetPack>,
    ) -> Result<Option<(WorldScene, usize)>, String> {
        if map_id.is_empty() {
            return Ok(None);
        }
        let entry = {
            let Ok(mut guard) = self.entries.lock() else {
                return Ok(None);
            };
            let Some(pos) = guard.iter().rposition(|e| e.map_id == map_id) else {
                return Ok(None);
            };
            if Arc::strong_count(&guard[pos].scene) != 1 {
                return Err("previous scene still in use".into());
            }
            guard.remove(pos)
        };
        let mut scene = match Arc::try_unwrap(entry.scene) {
            Ok(scene) => scene,
            Err(scene) => {
                self.put_back(entry.key, entry.map_id, scene);
                return Err("previous scene still in use".into());
            }
        };
        // On failure the old scene is dropped, not kept: a newer package of
        // the same map supersedes it, and two resident copies of one map
        // would double the worker's memory.
        scene
            .reload_changed(abs, assets)
            .map(|changed| Some((scene, changed)))
    }

    fn put_back(&self, key: CacheKey, map_id: String, scene: Arc<WorldScene>) {
        if let Ok(mut guard) = self.entries.lock() {
            let bytes = scene.estimated_bytes();
            guard.insert(
                0,
                CacheEntry {
                    key,
                    map_id,
                    scene,
                    bytes,
                    last_used: Instant::now(),
                },
            );
        }
    }

    fn insert(&self, key: CacheKey, map_id: &str, scene: Arc<WorldScene>) {
        let Ok(mut guard) = self.entries.lock() else {
            return;
        };
        let bytes = scene.estimated_bytes();
        if let Some(pos) = guard.iter().position(|e| e.key == key) {
            guard.remove(pos);
        }
        guard.push(CacheEntry {
            key,
            map_id: map_id.to_owned(),
            scene,
            bytes,
            last_used: Instant::now(),
        });
        // LRU eviction: drop the oldest while over budget or over the
        // world cap, always keeping the just-loaded world.
        while (guard.iter().map(|e| e.bytes).sum::<u64>() > self.max_bytes
            || guard.len() > MAX_CACHE_WORLDS)
            && guard.len() > 1
        {
            guard.remove(0);
        }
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

/// Parses `namespace:block_id[prop=val,...]` (defaulting the namespace to `minecraft`).
pub fn parse_block_spec(spec: &str) -> Result<(String, BTreeMap<String, String>), String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("empty block specification".into());
    }
    let (raw_id, raw_props) = match trimmed.find('[') {
        Some(open) => {
            if !trimmed.ends_with(']') {
                return Err(format!("unclosed '[' in block spec {spec:?}"));
            }
            (
                &trimmed[..open],
                Some(&trimmed[open + 1..trimmed.len() - 1]),
            )
        }
        None => (trimmed, None),
    };
    let raw_id = raw_id.trim();
    if raw_id.is_empty() {
        return Err(format!("missing block id in {spec:?}"));
    }
    let full_id = if raw_id.contains(':') {
        raw_id.to_owned()
    } else {
        format!("minecraft:{raw_id}")
    };
    let mut props = BTreeMap::new();
    if let Some(prop_str) = raw_props {
        for part in prop_str.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let Some((k, v)) = part.split_once('=') else {
                return Err(format!("invalid block property {part:?} in {spec:?}"));
            };
            let k = k.trim();
            let v = v.trim();
            if k.is_empty() || v.is_empty() {
                return Err(format!("invalid block property {part:?} in {spec:?}"));
            }
            props.insert(k.to_owned(), v.to_owned());
        }
    }
    Ok((full_id, props))
}

impl DisplayEntity {
    /// Builds a fixed (non-billboard) display entity from a transform and baked model.
    pub fn fixed(
        transform: Affine3x4,
        model: Option<Arc<BakedModel>>,
        fallback_color: Texel,
        brightness_override: Option<(u8, u8)>,
    ) -> Option<Self> {
        let inv = transform.invert()?;
        let local_bounds = match &model {
            Some(m) if !m.elements.is_empty() || !m.tris.is_empty() => {
                let mut acc: Option<Aabb> = None;
                for e in &m.elements {
                    acc = Some(acc.map_or(e.bounds, |a: Aabb| a.union(e.bounds)));
                }
                for t in &m.tris {
                    let b = Aabb::new(
                        t.v0[0].min(t.v1[0]).min(t.v2[0]),
                        t.v0[1].min(t.v1[1]).min(t.v2[1]),
                        t.v0[2].min(t.v1[2]).min(t.v2[2]),
                        t.v0[0].max(t.v1[0]).max(t.v2[0]),
                        t.v0[1].max(t.v1[1]).max(t.v2[1]),
                        t.v0[2].max(t.v1[2]).max(t.v2[2]),
                    );
                    acc = Some(acc.map_or(b, |a: Aabb| a.union(b)));
                }
                acc.unwrap_or(Aabb::UNIT)
            }
            _ => Aabb::UNIT,
        };
        let bounds = local_bounds.transform(&transform);
        Some(Self {
            bounds,
            inv_mat: inv,
            fwd_rot: Affine3x4::normal_matrix_from_inverse(&inv),
            model,
            fallback_color,
            brightness_override,
            billboard: 0,
            anchor: [transform.0[3], transform.0[7], transform.0[11]],
            view_range: f32::INFINITY,
            yaw: 0.0,
            pitch: 0.0,
            tail: Affine3x4::IDENTITY,
            see_through: false,
            item_tint: None,
            origin: Origin::None,
        })
    }
}

/// In-memory builder for synthetic mini-worlds used by studio previews and tests.
pub struct WorldSceneBuilder<'a> {
    assets: Option<&'a AssetPack>,
    scene: WorldScene,
    blocks: FxHashMap<(i32, i32, i32), u16>,
    biomes: FxHashMap<(i32, i32, i32), u8>,
    displays: Vec<DisplayEntity>,
    default_biome: u8,
    full_sky_light: bool,
}

impl<'a> WorldSceneBuilder<'a> {
    pub fn new(assets: Option<&'a AssetPack>) -> Self {
        Self {
            assets,
            scene: WorldScene::new(),
            blocks: FxHashMap::default(),
            biomes: FxHashMap::default(),
            displays: Vec::new(),
            default_biome: 0,
            full_sky_light: true,
        }
    }

    pub fn set_full_sky_light(&mut self, enabled: bool) -> &mut Self {
        self.full_sky_light = enabled;
        self
    }

    pub fn set_default_biome(&mut self, biome: &str) -> &mut Self {
        self.default_biome = self.scene.intern_biome(biome);
        self
    }

    pub fn set_biome(&mut self, x: i32, y: i32, z: i32, biome: &str) -> &mut Self {
        let id = self.scene.intern_biome(biome);
        self.biomes.insert((x, y, z), id);
        self
    }

    pub fn set_block(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        name: &str,
        props: &BTreeMap<String, String>,
    ) -> &mut Self {
        let def_id = self.scene.intern_def(name, props, self.assets);
        if def_id == 0 {
            self.blocks.remove(&(x, y, z));
        } else {
            self.blocks.insert((x, y, z), def_id);
        }
        self
    }

    pub fn set_block_spec(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        spec: &str,
    ) -> Result<&mut Self, String> {
        let (name, props) = parse_block_spec(spec)?;
        self.set_block(x, y, z, &name, &props);
        Ok(self)
    }

    pub fn add_display(&mut self, display: DisplayEntity) -> &mut Self {
        self.displays.push(display);
        self
    }

    /// Computes the tight world-space bounding box of all blocks currently placed in the builder.
    pub fn block_bounds(&self) -> Option<Aabb> {
        let mut acc: Option<Aabb> = None;
        for (&(x, y, z), &def_id) in &self.blocks {
            let def = self.scene.defs.get(usize::from(def_id));
            let local = def
                .and_then(|d| d.model_at(x, y, z))
                .and_then(|m| {
                    let mut b: Option<Aabb> = None;
                    for e in &m.elements {
                        b = Some(b.map_or(e.bounds, |cur: Aabb| cur.union(e.bounds)));
                    }
                    for t in &m.tris {
                        let tb = Aabb::new(
                            t.v0[0].min(t.v1[0]).min(t.v2[0]),
                            t.v0[1].min(t.v1[1]).min(t.v2[1]),
                            t.v0[2].min(t.v1[2]).min(t.v2[2]),
                            t.v0[0].max(t.v1[0]).max(t.v2[0]),
                            t.v0[1].max(t.v1[1]).max(t.v2[1]),
                            t.v0[2].max(t.v1[2]).max(t.v2[2]),
                        );
                        b = Some(b.map_or(tb, |cur: Aabb| cur.union(tb)));
                    }
                    b
                })
                .unwrap_or(Aabb::UNIT);
            let wb = Aabb::new(
                f64::from(x) + local.min_x,
                f64::from(y) + local.min_y,
                f64::from(z) + local.min_z,
                f64::from(x) + local.max_x,
                f64::from(y) + local.max_y,
                f64::from(z) + local.max_z,
            );
            acc = Some(acc.map_or(wb, |cur| cur.union(wb)));
        }
        acc
    }

    pub fn finish(mut self) -> WorldScene {
        let mut sections: FxHashMap<(i32, i32, i32), Box<[u16; 4096]>> = FxHashMap::default();
        for (&(x, y, z), &def_id) in &self.blocks {
            let cx = floor_div16(x);
            let cy = floor_div16(y);
            let cz = floor_div16(z);
            let lx = x.rem_euclid(16) as usize;
            let ly = y.rem_euclid(16) as usize;
            let lz = z.rem_euclid(16) as usize;
            let buf = sections
                .entry((cx, cy, cz))
                .or_insert_with(|| Box::new([0u16; 4096]));
            buf[(ly << 8) | (lz << 4) | lx] = def_id;
            if let Some(def) = self.scene.defs.get(usize::from(def_id))
                && def.light_level > 0
            {
                self.scene.chunks.entry((cx, cz)).or_default().lights.push((
                    x,
                    y,
                    z,
                    def.light_level,
                ));
            }
        }

        let mut biome_sections: FxHashMap<(i32, i32, i32), Box<[u8; 64]>> = FxHashMap::default();
        for (&(x, y, z), &biome_id) in &self.biomes {
            let cx = floor_div16(x);
            let cy = floor_div16(y);
            let cz = floor_div16(z);
            let x4 = (x.rem_euclid(16) / 4) as usize;
            let y4 = (y.rem_euclid(16) / 4) as usize;
            let z4 = (z.rem_euclid(16) / 4) as usize;
            let arr = biome_sections
                .entry((cx, cy, cz))
                .or_insert_with(|| Box::new([self.default_biome; 64]));
            arr[(y4 << 4) | (z4 << 2) | x4] = biome_id;
        }

        for ((cx, cy, cz), ids) in sections {
            let mut sec = SectionData {
                uniform: 0,
                blocks: Some(Blocks::pack(ids)),
                sky_light: self.full_sky_light.then_some(Nibbles::Uniform(15)),
                block_light: None,
                sky_saved: self.full_sky_light,
                sky_computed: false,
                block_computed: false,
                block_saved: false,
                biome_uniform: self.default_biome,
                biomes: biome_sections.remove(&(cx, cy, cz)),
                bricks: 0,
            };
            if self.full_sky_light {
                sec.block_light = Some(Nibbles::Uniform(0));
                sec.block_saved = true;
            }
            self.scene
                .chunks
                .entry((cx, cz))
                .or_default()
                .sections
                .insert(cy, sec);
            self.scene.update_bounds(cx, cy, cz);
        }

        for de in self.displays {
            let bounds = de.bounds;
            if de.see_through {
                self.scene.overlays.push(de);
            } else {
                let c_min_x = floor_div16(bounds.min_x.floor() as i32);
                let c_max_x = floor_div16(bounds.max_x.floor() as i32);
                let c_min_z = floor_div16(bounds.min_z.floor() as i32);
                let c_max_z = floor_div16(bounds.max_z.floor() as i32);
                for cz in c_min_z..=c_max_z {
                    for cx in c_min_x..=c_max_x {
                        self.scene
                            .chunks
                            .entry((cx, cz))
                            .or_default()
                            .displays
                            .push(de.clone());
                    }
                }
            }
            for (x, y, z) in [
                (bounds.min_x, bounds.min_y, bounds.min_z),
                (bounds.max_x, bounds.max_y, bounds.max_z),
            ] {
                self.scene.update_bounds(
                    floor_div16(x.floor() as i32),
                    floor_div16(y.floor() as i32),
                    floor_div16(z.floor() as i32),
                );
            }
        }

        for ch in self.scene.chunks.values_mut() {
            ch.max_section_y = ch.sections.keys().copied().max().unwrap_or(i32::MIN);
        }

        if self.scene.has_data {
            if !self.full_sky_light && self.scene.needs_light() {
                self.scene.compute_lighting();
            }
            self.scene.has_light = true;
        }
        if let Some(assets) = self.assets {
            self.scene.apply_biome_colormaps(assets);
        }
        self.scene.build_overhang_index(None);
        self.scene.refresh_all_bricks();
        self.scene.accel = Accel::build(&self.scene.chunks);
        self.scene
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
