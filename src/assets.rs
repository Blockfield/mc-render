//! Minecraft 1.21+ resource & modpack asset loader (`render-assets.zip`).
//!
//! Resolves blockstates (`variants` + `multipart`), parent model chains, `#ref` textures,
//! Mojang `BlockModelRotation` X/Y + `uvlock`, arbitrary rotated elements with `rescale`,
//! animated PNG strips, biome tints, fluids, and `builtin/entity` fallbacks.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use rustc_hash::FxHashMap;
use serde::Deserialize;
use zip::{CompressionMethod, ZipArchive};

use crate::math::{Aabb, Affine3x4, Mat3};
use crate::nbt::NbtValue;

pub const FACE_DOWN: usize = 0; // -Y
pub const FACE_UP: usize = 1; // +Y
pub const FACE_NORTH: usize = 2; // -Z
pub const FACE_SOUTH: usize = 3; // +Z
pub const FACE_WEST: usize = 4; // -X
pub const FACE_EAST: usize = 5; // +X

#[derive(Debug, Clone, Copy, Default)]
pub struct Texel {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

#[derive(Debug, Clone)]
pub struct TexImage {
    pub w: usize,
    pub h: usize,
    pub pix: Vec<Texel>,
    pub has_transparent: bool,
    pub has_translucent: bool,
    /// Half-size levels for minified sampling, built on the first minified sample.
    pub mips: Mips,
}

/// Up to [`MAX_MIP_LEVELS`] box-filtered levels below the base image, as the
/// client's block atlas mipmaps: without them a texture smaller than its
/// texels on screen samples one arbitrary texel per pixel and turns to noise.
#[derive(Debug, Clone, Default)]
pub struct Mips(OnceLock<Vec<MipLevel>>);

#[derive(Debug, Clone)]
pub struct MipLevel {
    w: usize,
    h: usize,
    pix: Vec<Texel>,
}

/// The client's default mipmap level count.
const MAX_MIP_LEVELS: usize = 4;

impl TexImage {
    /// Mip level, 0 being the base, whose texels best match a pixel that
    /// covers `footprint_sq` squared texels.
    #[inline]
    pub fn mip_level(footprint_sq: f32) -> usize {
        // round(log2(sqrt(x))) == (floor(log2(x)) + 1) / 2, read from the exponent bits.
        if footprint_sq <= 2.0 {
            0
        } else {
            (((footprint_sq.to_bits() >> 23) & 0xff) as usize - 126) / 2
        }
    }

    /// Nearest texel of mip `level`, or of the smallest level this texture has.
    #[inline]
    pub fn sample_level(&self, u: f32, v: f32, level: usize) -> Texel {
        if level == 0 {
            return self.sample(u, v);
        }
        let levels = self.mips.0.get_or_init(|| self.build_mips());
        let Some(m) = levels.get(level.min(levels.len()).wrapping_sub(1)) else {
            return self.sample(u, v);
        };
        let x = ((u.clamp(0.0, 1.0) * m.w as f32) as usize).min(m.w - 1);
        let y = ((v.clamp(0.0, 1.0) * m.h as f32) as usize).min(m.h - 1);
        m.pix[y * m.w + x]
    }

    fn build_mips(&self) -> Vec<MipLevel> {
        let mut levels: Vec<MipLevel> = Vec::new();
        let (mut w, mut h) = (self.w, self.h);
        while levels.len() < MAX_MIP_LEVELS && w % 2 == 0 && h % 2 == 0 && w >= 2 && h >= 2 {
            let src = levels.last().map_or(&self.pix[..], |l| &l.pix[..]);
            let (nw, nh) = (w / 2, h / 2);
            let mut pix = Vec::with_capacity(nw * nh);
            for y in 0..nh {
                for x in 0..nw {
                    let q = [
                        src[2 * y * w + 2 * x],
                        src[2 * y * w + 2 * x + 1],
                        src[(2 * y + 1) * w + 2 * x],
                        src[(2 * y + 1) * w + 2 * x + 1],
                    ];
                    pix.push(average_texels(&q));
                }
            }
            levels.push(MipLevel { w: nw, h: nh, pix });
            (w, h) = (nw, nh);
        }
        levels
    }
    /// Nearest texel, as the client samples block, item and font atlases.
    #[inline]
    pub fn sample(&self, u: f32, v: f32) -> Texel {
        if self.w == 0 || self.h == 0 {
            return Texel {
                r: 180,
                g: 180,
                b: 180,
                a: 255,
            };
        }
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        let x = ((u * self.w as f32) as usize).min(self.w - 1);
        let y = ((v * self.h as f32) as usize).min(self.h - 1);
        self.pix[y * self.w + x]
    }
}

/// Alpha-weighted mean, so transparent texels do not darken cutout edges.
fn average_texels(q: &[Texel; 4]) -> Texel {
    let a: u32 = q.iter().map(|t| t.a as u32).sum();
    let mean = |c: fn(&Texel) -> u8| -> u8 {
        let sum: u32 = if a == 0 {
            q.iter().map(|t| c(t) as u32).sum::<u32>() * 255
        } else {
            q.iter().map(|t| c(t) as u32 * t.a as u32).sum()
        };
        let div = if a == 0 { 4 * 255 } else { a };
        ((sum + div / 2) / div) as u8
    };
    Texel {
        r: mean(|t| t.r),
        g: mean(|t| t.g),
        b: mean(|t| t.b),
        a: ((a + 2) / 4) as u8,
    }
}

/// How a face tint is resolved. `Grass`, `Foliage` and `Water` follow the biome at the
/// block, `Redstone` and `Stem` the block state; `Fixed` is a constant colour.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TintKind {
    #[default]
    None,
    Grass,
    Foliage,
    Water,
    Redstone,
    Stem,
    Fixed,
}

impl TintKind {
    /// Tints the renderer resolves per hit instead of baking one colour into the face.
    pub fn is_dynamic(self) -> bool {
        matches!(
            self,
            Self::Grass | Self::Foliage | Self::Water | Self::Redstone | Self::Stem
        )
    }

    /// Tint kind and the plains/default colour for faces with a `tintindex` on `short`.
    pub fn for_block(short: &str) -> (Self, [f32; 3]) {
        use crate::biome::PLAINS;
        match short {
            "birch_leaves" => (Self::Fixed, [0.502, 0.655, 0.333]), // #80a755
            "spruce_leaves" => (Self::Fixed, [0.380, 0.600, 0.380]), // #619961
            "lily_pad" => (Self::Fixed, [0.125, 0.502, 0.188]),     // #208030
            "attached_melon_stem" | "attached_pumpkin_stem" => {
                (Self::Fixed, [0.878, 0.784, 0.078]) // #e0c814
            }
            "melon_stem" | "pumpkin_stem" => (Self::Stem, crate::biome::stem_color(7)),
            "redstone_wire" => (Self::Redstone, crate::biome::redstone_color(15)),
            "water" | "water_cauldron" | "bubble_column" => (Self::Water, PLAINS.water),
            s if s.contains("water") => (Self::Water, PLAINS.water),
            s if s.contains("leaves") || s.contains("vine") => (Self::Foliage, PLAINS.foliage),
            s if s.contains("grass") || s.contains("fern") || s.contains("sugar_cane") => {
                (Self::Grass, PLAINS.grass)
            }
            // A tintindex without a known colour source renders untinted, as the client does.
            _ => (Self::None, [1.0, 1.0, 1.0]),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BakedFace {
    pub present: bool,
    pub tex: Option<Arc<TexImage>>,
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    pub uv_rot: u16, // 0, 90, 180, 270 clockwise degrees
    /// Default (plains) colour; applied by [`BakedFace::sample`] outside the world renderer.
    pub tint: [f32; 3],
    pub tint_index: Option<i32>,
    pub tint_kind: TintKind,
    pub shade: bool,
    pub translucent: bool,
    pub emissive: bool,
    /// Block-space direction (`FACE_*`) whose full opaque neighbour hides this face.
    pub cullface: Option<u8>,
}

impl Default for BakedFace {
    fn default() -> Self {
        Self {
            present: false,
            tex: None,
            u0: 0.0,
            v0: 0.0,
            u1: 1.0,
            v1: 1.0,
            uv_rot: 0,
            tint: [1.0, 1.0, 1.0],
            tint_index: None,
            tint_kind: TintKind::None,
            shade: true,
            translucent: false,
            emissive: false,
            cullface: None,
        }
    }
}

impl BakedFace {
    /// Sample this face at element-local point `(lx, ly, lz)` on face `fi` of `box_aabb`.
    #[inline]
    pub fn sample(&self, fi: usize, lx: f64, ly: f64, lz: f64, b: &Aabb) -> Texel {
        let mut px = self.sample_raw(fi, lx, ly, lz, b);
        if self.tint[0] != 1.0 || self.tint[1] != 1.0 || self.tint[2] != 1.0 {
            px.r = ((px.r as f32 * self.tint[0]).clamp(0.0, 255.0)) as u8;
            px.g = ((px.g as f32 * self.tint[1]).clamp(0.0, 255.0)) as u8;
            px.b = ((px.b as f32 * self.tint[2]).clamp(0.0, 255.0)) as u8;
        }
        px
    }

    /// Like [`Self::sample`] without the default tint, for faces whose tint depends
    /// on the block position or state (`tint_kind.is_dynamic()`).
    #[inline]
    pub fn sample_raw(&self, fi: usize, lx: f64, ly: f64, lz: f64, b: &Aabb) -> Texel {
        let Some(tex) = &self.tex else {
            return Texel::default();
        };
        let [u, v] = self.uv_at(fi, lx, ly, lz, b);
        tex.sample(u, v)
    }

    pub(crate) fn uv_at(&self, fi: usize, lx: f64, ly: f64, lz: f64, b: &Aabb) -> [f32; 2] {
        let dx = (b.max_x - b.min_x).max(1e-6);
        let dy = (b.max_y - b.min_y).max(1e-6);
        let dz = (b.max_z - b.min_z).max(1e-6);
        let fx = ((lx - b.min_x) / dx).clamp(0.0, 1.0) as f32;
        let fy = ((ly - b.min_y) / dy).clamp(0.0, 1.0) as f32;
        let fz = ((lz - b.min_z) / dz).clamp(0.0, 1.0) as f32;

        // Mojang face-local (s, t) in [0..1] where s goes left->right looking at face,
        // and t goes top->bottom (matching PNG v=0 top).
        let (s, t) = match fi {
            FACE_UP => (fx, fz),
            FACE_DOWN => (fx, 1.0 - fz),
            FACE_NORTH => (1.0 - fx, 1.0 - fy),
            FACE_SOUTH => (fx, 1.0 - fy),
            FACE_WEST => (fz, 1.0 - fy),
            FACE_EAST => (1.0 - fz, 1.0 - fy),
            _ => (fx, 1.0 - fy),
        };
        let (rs, rt) = match self.uv_rot {
            90 => (t, 1.0 - s),
            180 => (1.0 - s, 1.0 - t),
            270 => (1.0 - t, s),
            _ => (s, t),
        };
        let u = self.u0 + (self.u1 - self.u0) * rs;
        let v = self.v0 + (self.v1 - self.v0) * rt;
        [u, v]
    }
}

#[derive(Debug, Clone)]
pub struct BakedElement {
    pub box_aabb: Aabb,
    pub faces: [BakedFace; 6],
    pub has_rot: bool,
    pub inv_mat: Affine3x4,
    pub fwd_rot: Mat3,
    pub bounds: Aabb,
    /// Vanilla single-sided quads (text ink/background): visible from the
    /// front only; a missed/transparent entry does not fall through to the
    /// back face.
    pub single_sided: bool,
}

#[derive(Debug, Clone)]
pub struct BakedTri {
    pub v0: [f64; 3],
    pub v1: [f64; 3],
    pub v2: [f64; 3],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub uv2: [f32; 2],
    /// World-axis-aligned geometric normal (unit length).
    pub n: [f64; 3],
    pub tex: Option<Arc<TexImage>>,
    pub tint: [f32; 3],
    pub shade: bool,
    pub translucent: bool,
    pub emissive: bool,
}

#[derive(Debug, Clone)]
pub struct BakedModel {
    pub elements: Vec<BakedElement>,
    /// Triangle soup for custom-loader meshes (Wavefront OBJ). Always baked
    /// into block space with the variant rotation applied.
    pub tris: Vec<BakedTri>,
    /// The blockstate matched a real model file that carries no geometry
    /// (e.g. an air parent or an intentionally blank model): render nothing,
    /// not a fallback cube.
    pub invisible: bool,
    pub full_opaque: bool,
    /// One unrotated element fills the cell with six opaque faces, so the block
    /// hides its neighbours' faces like vanilla's occluding shapes even when
    /// it carries cutout overlays (grass block sides).
    pub occludes: bool,
    pub is_full_cube: bool,
    pub transparent: bool,
    pub is_water: bool,
    pub cull_same_neighbor: bool,
    /// Bit per `FACE_*` direction used by some element face's `cullface`.
    pub cullface_dirs: u8,
    /// A `fusion:model` whose geometry could not be resolved; drawn as nothing and
    /// reported by the loader.
    pub fusion_unresolved: bool,
    pub light_level: u8,
}

/// Textures of one fluid: `still` for the flat surface and bottom, `flow` for sides and
/// sloped surfaces.
#[derive(Debug, Clone)]
pub struct FluidTextures {
    pub still: Arc<TexImage>,
    pub flow: Arc<TexImage>,
}

/// Baked `item_display` model: block-model elements or extruded `generated`
/// sprites, plus the merged `display` map keyed by `item_display` mode.
#[derive(Debug, Clone)]
pub struct BakedItem {
    pub model: Arc<BakedModel>,
    pub display: FxHashMap<String, RawDisplayEntry>,
}

/// What the parent chain of an item model reference baked down to.
enum ItemBuild {
    Baked(BakedItem),
    /// A `builtin/entity` model: the client renders it with entity code, so
    /// JSON geometry is absent but the merged `display` map still applies.
    BuiltinEntity(FxHashMap<String, RawDisplayEntry>),
}

/// Appearance of one item stack for `item_display`.
pub struct ResolvedStackItem {
    pub baked: Option<Arc<BakedItem>>,
    /// A `minecraft:custom_model_data` component (or legacy `CustomModelData`
    /// tag) was present but no matching override honoured it: the caller
    /// counts `ignoredCustomModelData`.
    pub ignored_cmd: bool,
    /// The model chain ended at `builtin/entity` with no pack geometry to
    /// stand in: the caller counts the item instead of drawing a cube.
    pub builtin_unresolved: bool,
}

impl BakedItem {
    /// Model `display` transform for an `item_display` mode (`none` and unknown
    /// modes are identity): `T(t/16) * Rx * Ry * Rz * S`, matching vanilla
    /// `display` JSON units (translation in 1/16 blocks, rotation in degrees).
    /// An explicit left-hand entry is used verbatim; only a missing one falls
    /// back to the mirrored right-hand entry (mirror = conjugation by
    /// `diag(-1, 1, 1)`, so x-translation flips sign and y/z-rotations negate).
    pub fn display_matrix(&self, mode: &str) -> Affine3x4 {
        if mode == "none" {
            return Affine3x4::IDENTITY;
        }
        if let Some(e) = self.display.get(mode) {
            return Self::compose_entry(e, 1.0);
        }
        let right_hand = match mode {
            "firstperson_lefthand" => "firstperson_righthand",
            "thirdperson_lefthand" => "thirdperson_righthand",
            _ => return Affine3x4::IDENTITY,
        };
        match self.display.get(right_hand) {
            Some(e) => Self::compose_entry(e, -1.0),
            None => Affine3x4::IDENTITY,
        }
    }

    fn compose_entry(e: &RawDisplayEntry, hand: f64) -> Affine3x4 {
        Affine3x4::translation(
            hand * e.translation[0] / 16.0,
            e.translation[1] / 16.0,
            e.translation[2] / 16.0,
        )
        .mul(&euler_xyz(
            e.rotation[0].to_radians(),
            hand * e.rotation[1].to_radians(),
            hand * e.rotation[2].to_radians(),
        ))
        .mul(&Affine3x4::scale(e.scale[0], e.scale[1], e.scale[2]))
    }
}

/// Euler XYZ rotation matrix (`R = Rx * Ry * Rz`).
pub fn euler_xyz(rx: f64, ry: f64, rz: f64) -> Affine3x4 {
    Affine3x4::from_axis_angle(1.0, 0.0, 0.0, rx)
        .mul(&Affine3x4::from_axis_angle(0.0, 1.0, 0.0, ry))
        .mul(&Affine3x4::from_axis_angle(0.0, 0.0, 1.0, rz))
}

#[derive(Debug, Clone)]
pub(crate) struct SignGeometry {
    pub board: Aabb,
    pub transform: Affine3x4,
    pub hanging: bool,
    wall: bool,
}

impl SignGeometry {
    pub(crate) fn from_state(name: &str, props: &BTreeMap<String, String>) -> Option<Self> {
        let hanging = name.ends_with("_hanging_sign");
        let wall = name.ends_with("_wall_sign") || name.ends_with("_wall_hanging_sign");
        name.strip_suffix("_sign")?;
        let degrees: f64 = if wall {
            match props.get("facing").map(String::as_str) {
                Some("east") => 90.0,
                Some("north") => 180.0,
                Some("west") => 270.0,
                _ => 0.0,
            }
        } else {
            let rotation: u8 = props
                .get("rotation")
                .and_then(|r| r.parse().ok())
                .unwrap_or(0);
            -22.5 * f64::from(rotation % 16)
        };
        let transform = Affine3x4::translation(0.5, 0.0, 0.5)
            .mul(&Affine3x4::from_axis_angle(
                0.0,
                1.0,
                0.0,
                degrees.to_radians(),
            ))
            .mul(&Affine3x4::translation(-0.5, 0.0, -0.5));
        let board = if hanging {
            Aabb::new(
                1.0 / 16.0,
                0.0,
                7.0 / 16.0,
                15.0 / 16.0,
                10.0 / 16.0,
                9.0 / 16.0,
            )
        } else if wall {
            Aabb::new(0.0, 4.5 / 16.0, 0.0, 1.0, 12.5 / 16.0, 2.0 / 16.0)
        } else {
            Aabb::new(0.0, 0.5, 7.0 / 16.0, 1.0, 1.0, 9.0 / 16.0)
        };
        Some(Self {
            board,
            transform,
            hanging,
            wall,
        })
    }

    fn elements(
        &self,
        props: &BTreeMap<String, String>,
        wood: Arc<TexImage>,
        chain: Arc<TexImage>,
    ) -> Vec<BakedElement> {
        let mut elements = Vec::new();
        let mut add = |bounds: Aabb, tex: &Arc<TexImage>, local: Affine3x4| {
            let fwd = self.transform.mul(&local);
            let inv = fwd.invert().expect("rigid sign transform");
            elements.push(BakedElement {
                box_aabb: bounds,
                faces: std::array::from_fn(|_| BakedFace {
                    present: true,
                    tex: Some(tex.clone()),
                    ..Default::default()
                }),
                has_rot: true,
                inv_mat: inv,
                fwd_rot: Affine3x4::normal_matrix_from_inverse(&inv),
                bounds: bounds.transform(&fwd),
                single_sided: false,
            });
        };
        add(self.board, &wood, Affine3x4::IDENTITY);
        if self.hanging {
            if self.wall {
                add(
                    Aabb::new(0.0, 13.0 / 16.0, 6.5 / 16.0, 1.0, 1.0, 9.5 / 16.0),
                    &wood,
                    Affine3x4::IDENTITY,
                );
            }
            let angled = !self.wall && props.get("attached").is_some_and(|p| p == "true");
            for x in [3.5 / 16.0, 12.5 / 16.0] {
                let y = self.board.max_y;
                let (top, local) = if angled {
                    let angle = if x < 0.5 { -0.67 } else { 0.67 };
                    let local = Affine3x4::translation(x, y, 0.0)
                        .mul(&Affine3x4::from_axis_angle(0.0, 0.0, 1.0, angle))
                        .mul(&Affine3x4::translation(-x, -y, 0.0));
                    (y + 7.15 / 16.0, local)
                } else {
                    (
                        if self.wall { 13.0 / 16.0 } else { 1.0 },
                        Affine3x4::IDENTITY,
                    )
                };
                add(
                    Aabb::new(x - 0.025, y, 0.477, x + 0.025, top, 0.523),
                    &chain,
                    local,
                );
            }
        } else if !self.wall {
            add(
                Aabb::new(7.0 / 16.0, 0.0, 7.0 / 16.0, 9.0 / 16.0, 0.5, 9.0 / 16.0),
                &wood,
                Affine3x4::IDENTITY,
            );
        }
        elements
    }
}

pub struct CloudPattern {
    pub w: usize,
    pub h: usize,
    pub solid: Vec<bool>,
}

impl CloudPattern {
    #[inline]
    pub fn is_solid(&self, cx: i32, cz: i32) -> bool {
        let x = cx.rem_euclid(self.w as i32) as usize;
        let z = cz.rem_euclid(self.h as i32) as usize;
        self.solid[z * self.w + x]
    }
}

/// One variant/multipart apply resolved to bakeable inputs.
struct ResolvedApply {
    raw_elems: Vec<RawElement>,
    obj_meshes: Vec<ObjMesh>,
    textures: FxHashMap<String, String>,
    /// The model uses the `fusion:model` loader: its connection rules are not modelled,
    /// only the base geometry with the first tile of each connecting texture strip.
    fusion: bool,
}

/// Blockstate entries that apply to one block state: one group per matching
/// variant or multipart part, plus whether the blockstate is multipart.
type StateGroups = (bool, Vec<Vec<RawVariantApply>>);

/// Thread-safe lazy asset pack backed by `render-assets.zip` kept in memory.
/// Where an asset's bytes sit in the pack: stored or raw-deflate.
#[derive(Clone, Copy)]
struct Entry {
    start: u64,
    compressed: u32,
    size: u32,
    deflated: bool,
}

enum Source {
    File(Mutex<File>),
    Bytes(Vec<u8>),
}

enum AssetLayer {
    Dir(PathBuf),
    Zip {
        source: Source,
        index: FxHashMap<Box<str>, Entry>,
    },
}

fn safe_relative_path(name: &str) -> Option<&Path> {
    if name.is_empty() || name.contains('\\') || name.contains('\0') {
        return None;
    }
    let path = Path::new(name);
    if path.is_absolute() {
        return None;
    }
    let mut has_component = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_component = true,
            Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_)
            | Component::CurDir => return None,
        }
    }
    has_component.then_some(path)
}

impl AssetLayer {
    fn open_dir(dir: &Path) -> Result<Self, String> {
        if !dir.is_dir() {
            return Err(format!("assets directory not found: {}", dir.display()));
        }
        Ok(Self::Dir(dir.to_path_buf()))
    }

    fn open_zip(path: &Path) -> Result<Self, String> {
        let problem = |e| format!("open assets {}: {e}", path.display());
        let file = File::open(path).map_err(problem)?;
        let index = zip_index(&mut Cursor::new(std::fs::read(path).map_err(problem)?))?;
        Ok(Self::Zip {
            source: Source::File(Mutex::new(file)),
            index,
        })
    }

    fn from_zip_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let index = zip_index(&mut Cursor::new(&bytes))?;
        Ok(Self::Zip {
            source: Source::Bytes(bytes),
            index,
        })
    }

    fn read_file(&self, name: &str) -> Option<Vec<u8>> {
        match self {
            Self::Dir(root) => {
                let rel = safe_relative_path(name)?;
                let full = root.join(rel);
                if !full.is_file() {
                    return None;
                }
                std::fs::read(full).ok()
            }
            Self::Zip { source, index } => {
                let e = *index.get(name)?;
                let mut raw;
                let compressed = match source {
                    Source::Bytes(bytes) => bytes.get(
                        e.start as usize..(e.start as usize).checked_add(e.compressed as usize)?,
                    )?,
                    Source::File(file) => {
                        raw = vec![0; e.compressed as usize];
                        let mut f = file.lock().ok()?;
                        f.seek(SeekFrom::Start(e.start)).ok()?;
                        f.read_exact(&mut raw).ok()?;
                        &raw[..]
                    }
                };
                if !e.deflated {
                    return Some(compressed.to_vec());
                }
                let mut buf = Vec::with_capacity(e.size as usize);
                flate2::read::DeflateDecoder::new(compressed)
                    .take(e.size as u64)
                    .read_to_end(&mut buf)
                    .ok()?;
                (buf.len() == e.size as usize).then_some(buf)
            }
        }
    }
}

pub struct AssetPack {
    layers: Vec<AssetLayer>,
    tex_cache: RwLock<FxHashMap<String, Option<Arc<TexImage>>>>,
    model_cache: RwLock<FxHashMap<String, Option<Arc<RawModel>>>>,
    bs_cache: RwLock<FxHashMap<String, Option<Arc<RawBlockstate>>>>,
    baked_memo: RwLock<FxHashMap<String, Option<Arc<BakedModel>>>>,
    /// Blockstate entries per (block, properties): walking the JSON once serves the
    /// first bake and the weighted-variant precompute.
    groups_cache: RwLock<FxHashMap<String, Arc<StateGroups>>>,
    item_memo: RwLock<FxHashMap<String, Option<Arc<BakedItem>>>>,
    font_memo: RwLock<FxHashMap<String, Option<Arc<FontPack>>>>,
    pub clouds: Option<CloudPattern>,
    pub sun: Option<Arc<TexImage>>,
    /// Vanilla `textures/colormap/grass.png` and `foliage.png` when the pack has
    /// them; biome grass/foliage tints are looked up by temperature/downfall.
    pub grass_map: Option<Arc<TexImage>>,
    pub foliage_map: Option<Arc<TexImage>>,
}

/// Reads the central directory once; entries the worker cannot read raw
/// (encrypted, oversized or not stored/deflated) are skipped like missing files.
fn zip_index<R: Read + Seek>(reader: &mut R) -> Result<FxHashMap<Box<str>, Entry>, String> {
    let mut archive = ZipArchive::new(reader).map_err(|e| format!("invalid assets zip: {e}"))?;
    let mut index = FxHashMap::default();
    for i in 0..archive.len() {
        let Ok(f) = archive.by_index_raw(i) else {
            continue;
        };
        let deflated = match f.compression() {
            CompressionMethod::Stored => false,
            CompressionMethod::Deflated => true,
            _ => continue,
        };
        let (Ok(compressed), Ok(size)) =
            (u32::try_from(f.compressed_size()), u32::try_from(f.size()))
        else {
            continue;
        };
        if f.encrypted() || f.is_dir() {
            continue;
        }
        let entry = Entry {
            start: f.data_start(),
            compressed,
            size,
            deflated,
        };
        index.insert(f.name().into(), entry);
    }
    Ok(index)
}

impl AssetPack {
    pub fn open(path: &Path) -> Result<Self, String> {
        Ok(Self::with_layers(vec![AssetLayer::open_zip(path)?]))
    }

    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        Ok(Self::with_layers(vec![AssetLayer::open_dir(dir)?]))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        Ok(Self::with_layers(vec![AssetLayer::from_zip_bytes(bytes)?]))
    }

    /// Opens an asset pack where later override directories take precedence over earlier ones,
    /// and all override directories take precedence over the optional base zip archive.
    pub fn open_layered(
        base_zip: Option<&Path>,
        override_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(override_dirs.len() + usize::from(base_zip.is_some()));
        for dir in override_dirs.iter().rev() {
            layers.push(AssetLayer::open_dir(dir)?);
        }
        if let Some(zip_path) = base_zip {
            layers.push(AssetLayer::open_zip(zip_path)?);
        }
        if layers.is_empty() {
            return Err("no asset sources provided".into());
        }
        Ok(Self::with_layers(layers))
    }

    /// Creates a layered asset pack from optional in-memory zip bytes and override directories.
    pub fn from_bytes_with_dirs(
        base_zip: Option<Vec<u8>>,
        override_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(override_dirs.len() + usize::from(base_zip.is_some()));
        for dir in override_dirs.iter().rev() {
            layers.push(AssetLayer::open_dir(dir)?);
        }
        if let Some(bytes) = base_zip {
            layers.push(AssetLayer::from_zip_bytes(bytes)?);
        }
        if layers.is_empty() {
            return Err("no asset sources provided".into());
        }
        Ok(Self::with_layers(layers))
    }

    fn with_layers(layers: Vec<AssetLayer>) -> Self {
        let mut pack = Self {
            layers,
            tex_cache: RwLock::new(FxHashMap::default()),
            model_cache: RwLock::new(FxHashMap::default()),
            bs_cache: RwLock::new(FxHashMap::default()),
            baked_memo: RwLock::new(FxHashMap::default()),
            groups_cache: RwLock::new(FxHashMap::default()),
            item_memo: RwLock::new(FxHashMap::default()),
            font_memo: RwLock::new(FxHashMap::default()),
            clouds: None,
            sun: None,
            grass_map: None,
            foliage_map: None,
        };
        if let Some(raw) = pack.read_file("assets/minecraft/textures/environment/clouds.png")
            && let Some(tex) = decode_png_raw(&raw, false)
        {
            let solid = tex.pix.iter().map(|p| p.a > 127).collect();
            pack.clouds = Some(CloudPattern {
                w: tex.w,
                h: tex.h,
                solid,
            });
        }
        if let Some(raw) = pack.read_file("assets/minecraft/textures/environment/sun.png") {
            pack.sun = decode_png_raw(&raw, false).map(Arc::new);
        }
        for path in [
            "assets/minecraft/textures/colormap/grass.png",
            "assets/minecraft/textures/colormap/foliage.png",
        ] {
            let is_grass = path.contains("grass");
            if let Some(raw) = pack.read_file(path)
                && let Some(tex) = decode_png_raw(&raw, false)
                && tex.w > 0
                && tex.h > 0
                && !tex.pix.is_empty()
            {
                let tex = Some(Arc::new(tex));
                if is_grass {
                    pack.grass_map = tex;
                } else {
                    pack.foliage_map = tex;
                }
            }
        }
        pack
    }

    /// Reads an asset file from the highest-precedence layer that contains it.
    pub fn read_asset(&self, name: &str) -> Option<Vec<u8>> {
        self.read_file(name)
    }

    pub(crate) fn read_file(&self, name: &str) -> Option<Vec<u8>> {
        for layer in &self.layers {
            if let Some(bytes) = layer.read_file(name) {
                return Some(bytes);
            }
        }
        None
    }

    /// Lists up to `max` distinct property states declared in the blockstate JSON for `full_name`.
    pub fn blockstate_variants(
        &self,
        full_name: &str,
        max: usize,
    ) -> Vec<BTreeMap<String, String>> {
        if max == 0 {
            return Vec::new();
        }
        let (ns, raw_name) = split_ns(full_name);
        let clean_name = raw_name.split('[').next().unwrap_or(raw_name);
        let Some(bs) = self
            .blockstate(ns, raw_name)
            .or_else(|| self.blockstate(ns, clean_name))
        else {
            return vec![BTreeMap::new()];
        };
        if !bs.variants.is_empty() {
            let mut keys: Vec<&str> = bs.variants.keys().map(String::as_str).collect();
            keys.sort_unstable();
            return keys
                .into_iter()
                .take(max)
                .map(parse_variant_key_props)
                .collect();
        }
        if !bs.multipart.is_empty() {
            let mut domain: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            for part in &bs.multipart {
                if let Some(when) = &part.when {
                    collect_when_props(when, &mut domain);
                }
            }
            if domain.is_empty() {
                return vec![BTreeMap::new()];
            }
            let props: Vec<(String, Vec<String>)> = domain
                .into_iter()
                .map(|(k, vals)| {
                    let mut list: Vec<String> = vals.into_iter().collect();
                    if list.len() == 1 {
                        if list[0] == "true" {
                            list.insert(0, "false".to_owned());
                        } else if list[0] == "false" {
                            list.push("true".to_owned());
                        } else {
                            list.insert(0, "none".to_owned());
                        }
                    }
                    (k, list)
                })
                .collect();
            let mut out = Vec::new();
            let mut current = BTreeMap::new();
            enumerate_prop_combos(&props, 0, max, &mut current, &mut out);
            if !out.is_empty() {
                return out;
            }
        }
        vec![BTreeMap::new()]
    }

    pub fn texture(&self, reference: &str) -> Option<Arc<TexImage>> {
        let (reference, first_tile) = match reference.strip_suffix(FIRST_TILE) {
            Some(plain) => (plain, true),
            None => (reference, false),
        };
        let (ns, path) = split_ns(reference);
        let file = format!("assets/{ns}/textures/{path}.png");
        let key = if first_tile {
            format!("{file}{FIRST_TILE}")
        } else {
            file.clone()
        };
        if let Some(cached) = self.tex_cache.read().ok()?.get(&key) {
            return cached.clone();
        }
        let decoded = self
            .read_file(&file)
            .and_then(|raw| {
                let mcmeta = self.read_file(&format!("{file}.mcmeta"));
                decode_png_raw(&raw, false).map(|tex| {
                    select_animation_frame(
                        tex,
                        mcmeta.as_deref(),
                        !path.starts_with("painting/") && !path.starts_with("entity/"),
                    )
                })
            })
            .map(|tex| if first_tile { first_tile_of(tex) } else { tex })
            .map(Arc::new);
        if let Ok(mut w) = self.tex_cache.write() {
            return w.entry(key).or_insert(decoded).clone();
        }
        decoded
    }

    fn blockstate(&self, ns: &str, name: &str) -> Option<Arc<RawBlockstate>> {
        let key = format!("assets/{ns}/blockstates/{name}.json");
        if let Some(cached) = self.bs_cache.read().ok()?.get(&key) {
            return cached.clone();
        }
        let parsed = self
            .read_file(&key)
            .and_then(|raw| serde_json::from_slice::<RawBlockstate>(&raw).ok())
            .map(Arc::new);
        if let Ok(mut w) = self.bs_cache.write() {
            return w.entry(key).or_insert(parsed).clone();
        }
        parsed
    }

    fn model(&self, reference: &str) -> Option<Arc<RawModel>> {
        let (ns, path) = split_ns(reference);
        let key = format!("assets/{ns}/models/{path}.json");
        if let Some(cached) = self.model_cache.read().ok()?.get(&key) {
            return cached.clone();
        }
        let parsed = self
            .read_file(&key)
            .and_then(|raw| serde_json::from_slice::<RawModel>(&raw).ok())
            .map(Arc::new);
        if let Ok(mut w) = self.model_cache.write() {
            return w.entry(key).or_insert(parsed).clone();
        }
        parsed
    }

    pub fn resolve_model(
        &self,
        full_name: &str,
        props: &BTreeMap<String, String>,
        cache_key: &str,
    ) -> Option<Arc<BakedModel>> {
        self.resolve_model_variant(full_name, props, cache_key, 0)
    }

    /// Like [`Self::resolve_model`] with the weighted variants fixed by `choices`
    /// (one byte per [`VariantPlan`] choice point, as returned by [`VariantPlan::choose`]);
    /// `cache_key` must differ per `choices`.
    pub fn resolve_model_variant(
        &self,
        full_name: &str,
        props: &BTreeMap<String, String>,
        cache_key: &str,
        choices: u64,
    ) -> Option<Arc<BakedModel>> {
        if let Some(cached) = self.baked_memo.read().ok()?.get(cache_key) {
            return cached.clone();
        }
        let built = self
            .build_baked_model(full_name, props, &choices.to_le_bytes())
            .map(Arc::new);
        if let Ok(mut w) = self.baked_memo.write() {
            return w.entry(cache_key.to_owned()).or_insert(built).clone();
        }
        built
    }

    /// Resolves an item model (`assets/<ns>/models/item/*.json`) for `item_display`
    /// entities: parent chain, `display` transforms per `item_display` mode, and either
    /// block-model elements or `builtin/generated` layer sprites extruded per vanilla
    /// `ItemModelGenerator` (one thin box per opaque span, front/back cutout faces).
    /// `builtin/entity` models (shield, chest items, ...) have no JSON geometry and
    /// resolve to `None`; use [`Self::resolve_item_stack`] to render those through
    /// the block-entity models instead.
    pub fn resolve_item(&self, item_id: &str) -> Option<Arc<BakedItem>> {
        let model_ref = item_model_ref(item_id);
        if let Some(cached) = self.item_memo.read().ok()?.get(&model_ref) {
            return cached.clone();
        }
        let built = match self.build_item_from(&model_ref)? {
            ItemBuild::Baked(baked) => Some(Arc::new(baked)),
            ItemBuild::BuiltinEntity(_) => None,
        };
        if let Ok(mut w) = self.item_memo.write() {
            return w.entry(model_ref).or_insert(built).clone();
        }
        built
    }

    /// Resolves the appearance of an item stack for `item_display`: the
    /// `minecraft:item_model` component (if any) selects the base model, then the
    /// last matching `overrides` entry wins like in the 1.21.1 client (every
    /// predicate is a `value >= threshold` test; `custom_model_data` reads
    /// `floats[0]`, `damage` is the damage fraction, `damaged` is 0/1, `count`
    /// is the stack size, everything else defaults to 0). Models under
    /// `builtin/entity` fall back to the block-entity geometry in
    /// `block_entity` (chest, bed, banner, head, shulker box, decorated pot) or a
    /// static shield/trident model when the pack has its entity texture.
    pub fn resolve_item_stack(
        &self,
        item_id: &str,
        model_override: Option<&str>,
        stack: &FxHashMap<String, NbtValue>,
    ) -> ResolvedStackItem {
        let base_ref = model_override.map_or_else(|| item_model_ref(item_id), item_model_ref);
        let (model_ref, used_cmd) = self
            .select_item_override(&base_ref, stack)
            .unwrap_or((base_ref.clone(), false));
        let built = self.build_item_from(&model_ref);
        let baked = match built {
            Some(ItemBuild::Baked(baked)) => Some(self.memo_item(&model_ref, baked)),
            Some(ItemBuild::BuiltinEntity(display)) => {
                let components = stack.get("components").and_then(NbtValue::as_compound);
                crate::block_entity::bake_item(self, item_id, components).map(|model| {
                    Arc::new(BakedItem {
                        model: Arc::new(model),
                        display,
                    })
                })
            }
            None => None,
        };
        let builtin_unresolved = baked.is_none() && self.item_hits_builtin(&model_ref);
        let ignored_cmd = custom_model_data_present(stack) && !(used_cmd && baked.is_some());
        ResolvedStackItem {
            baked,
            ignored_cmd,
            builtin_unresolved,
        }
    }

    fn memo_item(&self, model_ref: &str, baked: BakedItem) -> Arc<BakedItem> {
        if let Some(hit) = self
            .item_memo
            .read()
            .ok()
            .and_then(|m| m.get(model_ref).cloned())
            .flatten()
        {
            return hit;
        }
        let arc = Arc::new(baked);
        if let Ok(mut w) = self.item_memo.write() {
            return w
                .entry(model_ref.to_owned())
                .or_insert(Some(arc.clone()))
                .clone()
                .expect("just inserted");
        }
        arc
    }

    /// Last `overrides` entry of the item's own model file whose predicates all
    /// hold, like the 1.21.1 client. Returns the target model reference and
    /// whether the winning entry tested `custom_model_data`.
    fn select_item_override(
        &self,
        base_ref: &str,
        stack: &FxHashMap<String, NbtValue>,
    ) -> Option<(String, bool)> {
        let model = self.model(base_ref)?;
        if model.overrides.is_empty() {
            return None;
        }
        let count = stack
            .get("count")
            .or_else(|| stack.get("Count"))
            .and_then(NbtValue::as_i32)
            .unwrap_or(1);
        let mut won: Option<&RawOverride> = None;
        for candidate in &model.overrides {
            let holds = candidate.predicate.iter().all(|(key, threshold)| {
                threshold
                    .as_f64()
                    .is_some_and(|t| predicate_value(predicate_short_name(key), stack, count) >= t)
            });
            if holds {
                won = Some(candidate);
            }
        }
        won.map(|w| {
            let used_cmd = w
                .predicate
                .keys()
                .any(|k| predicate_short_name(k) == "custom_model_data");
            (normalize_model_ref(&w.model), used_cmd)
        })
    }

    /// Whether the parent chain of an item model reference ends at a
    /// `builtin/` model (entity rendering in the client).
    fn item_hits_builtin(&self, model_ref: &str) -> bool {
        let mut cur = model_ref.to_owned();
        for _ in 0..16 {
            let Some(m) = self.model(&cur) else {
                return false;
            };
            match m.parent.clone() {
                Some(p) if p == "builtin/generated" => return false,
                Some(p) if p.starts_with("builtin/") => return true,
                Some(p) if p.ends_with("item/generated") => {
                    let (pns, ppath) = split_ns(&p);
                    cur = format!("{pns}:{ppath}");
                }
                Some(p) => {
                    cur = if p.contains(':') {
                        p
                    } else {
                        format!("minecraft:{p}")
                    };
                }
                None => return false,
            }
        }
        false
    }

    /// Resolves an arbitrary item model JSON payload using this pack for parent models and textures.
    pub fn resolve_item_json(&self, raw_json: &[u8], name: &str) -> Result<Arc<BakedItem>, String> {
        let model: RawModel = serde_json::from_slice(raw_json)
            .map_err(|e| format!("invalid item model JSON: {e}"))?;
        match self.build_item_with_first(Some(model), name) {
            Some(ItemBuild::Baked(baked)) => Ok(Arc::new(baked)),
            Some(ItemBuild::BuiltinEntity(_)) => Err(format!(
                "item model {name:?} uses builtin/entity without JSON geometry"
            )),
            None => Err(format!(
                "item model {name:?} produced no renderable geometry"
            )),
        }
    }

    fn build_item_from(&self, model_ref: &str) -> Option<ItemBuild> {
        self.build_item_with_first(None, model_ref)
    }

    fn build_item_with_first(
        &self,
        mut first_model: Option<RawModel>,
        model_ref: &str,
    ) -> Option<ItemBuild> {
        let mut cur = model_ref.to_owned();
        let mut textures = FxHashMap::default();
        let mut display: FxHashMap<String, RawDisplayEntry> = FxHashMap::default();
        let mut elements: Vec<RawElement> = Vec::new();
        let mut generated = false;
        for _ in 0..16 {
            let owned_first = first_model.take();
            let loaded_model;
            let m = if let Some(ref fm) = owned_first {
                fm
            } else if let Some(found) = self.model(&cur) {
                loaded_model = found;
                &loaded_model
            } else if apply_builtin_parent_defaults(&cur, &mut display, &mut generated) {
                break;
            } else {
                return None;
            };
            for (k, v) in &m.display {
                display.entry(k.clone()).or_insert_with(|| v.clone());
            }
            for (k, v) in &m.textures {
                textures.entry(k.clone()).or_insert_with(|| v.clone());
            }
            if elements.is_empty() && !m.elements.is_empty() {
                elements = m.elements.clone();
            }
            match m.parent.clone() {
                Some(p) if p == "builtin/generated" => {
                    generated = true;
                    break;
                }
                Some(p) if p.ends_with("item/generated") => {
                    let (pns, ppath) = split_ns(&p);
                    cur = format!("{pns}:{ppath}");
                }
                Some(p) if p.starts_with("builtin/") => {
                    return Some(ItemBuild::BuiltinEntity(std::mem::take(&mut display)));
                }
                Some(p) => {
                    cur = if p.contains(':') {
                        p
                    } else {
                        format!("minecraft:{p}")
                    };
                }
                None => break,
            }
        }
        if !elements.is_empty() {
            let short = model_ref.rsplit('/').next().unwrap_or(model_ref);
            let mut baked = Vec::new();
            for re in &elements {
                if let Some(be) = self.bake_element(re, &textures, 0, 0, false, short, false, false)
                {
                    baked.push(be);
                }
            }
            if baked.is_empty() {
                return None;
            }
            let transparent = baked.iter().any(|e| {
                e.faces.iter().any(|f| {
                    f.present
                        && (f.translucent || f.tex.as_ref().is_some_and(|t| t.has_transparent))
                })
            });
            return Some(ItemBuild::Baked(BakedItem {
                model: Arc::new(BakedModel {
                    elements: baked,
                    tris: Vec::new(),
                    invisible: false,
                    full_opaque: false,
                    occludes: false,
                    is_full_cube: false,
                    transparent,
                    is_water: false,
                    cull_same_neighbor: false,
                    cullface_dirs: 0,
                    fusion_unresolved: false,
                    light_level: 0,
                }),
                display,
            }));
        }
        if generated {
            return self.build_generated_item(&textures).map(|model| {
                ItemBuild::Baked(BakedItem {
                    model: Arc::new(model),
                    display,
                })
            });
        }
        None
    }

    fn build_generated_item(&self, textures: &FxHashMap<String, String>) -> Option<BakedModel> {
        let mut baked = Vec::new();
        for layer in 0..16 {
            let key = format!("layer{layer}");
            let Some(r) = textures.get(&key) else {
                continue;
            };
            let resolved = resolve_tex_ref(r, textures);
            if resolved.is_empty() {
                continue;
            }
            let Some(tex) = self.texture(&resolved) else {
                continue;
            };
            if tex.w == 0 || tex.h == 0 {
                continue;
            }
            let ux = 16.0 / tex.w as f64;
            let uy = 16.0 / tex.h as f64;
            let opaque = |x: i64, y: i64| {
                x >= 0
                    && y >= 0
                    && (x as usize) < tex.w
                    && (y as usize) < tex.h
                    && tex.pix[y as usize * tex.w + x as usize].a > 12
            };
            // ItemModelGenerator: one front and back quad plus a side quad on
            // every edge towards a transparent pixel, coloured by that pixel.
            // Interior sides must not exist: they leak as bright seams.
            for y in 0..tex.h {
                for x in 0..tex.w {
                    let (xi, yi) = (x as i64, y as i64);
                    if !opaque(xi, yi) {
                        continue;
                    }
                    let (u0, u1) = (x as f64 * ux, (x + 1) as f64 * ux);
                    let (v0, v1) = (y as f64 * uy, (y + 1) as f64 * uy);
                    let px_uv = Some(vec![u0, v0, u1, v1]);
                    let faces = [
                        ("north", true),
                        ("south", true),
                        ("up", !opaque(xi, yi - 1)),
                        ("down", !opaque(xi, yi + 1)),
                        ("west", !opaque(xi - 1, yi)),
                        ("east", !opaque(xi + 1, yi)),
                    ]
                    .into_iter()
                    .filter(|&(_, on)| on)
                    .map(|(n, _)| {
                        let uv = if n == "north" || n == "south" {
                            None
                        } else {
                            px_uv.clone()
                        };
                        (
                            n.to_owned(),
                            RawElemFace {
                                uv,
                                texture: resolved.clone(),
                                rotation: 0,
                                tintindex: Some(layer),
                                cullface: None,
                            },
                        )
                    })
                    .collect();
                    let re = RawElement {
                        from: [x as f64 * ux, (tex.h - y - 1) as f64 * uy, 7.5],
                        to: [(x + 1) as f64 * ux, (tex.h - y) as f64 * uy, 8.5],
                        rotation: None,
                        shade: None,
                        faces,
                    };
                    if let Some(be) =
                        self.bake_element(&re, textures, 0, 0, false, "generated", false, false)
                    {
                        baked.push(be);
                    }
                }
            }
        }
        if baked.is_empty() {
            return None;
        }
        let transparent = baked.iter().any(|e| {
            e.faces.iter().any(|f| {
                f.present && (f.translucent || f.tex.as_ref().is_some_and(|t| t.has_transparent))
            })
        });
        Some(BakedModel {
            elements: baked,
            tris: Vec::new(),
            invisible: false,
            full_opaque: false,
            occludes: false,
            is_full_cube: false,
            transparent,
            is_water: false,
            cull_same_neighbor: false,
            cullface_dirs: 0,
            fusion_unresolved: false,
            light_level: 0,
        })
    }

    /// Pre-baked models of the block state's weighted-variant combinations, `None`
    /// when the state has a single fixed model. The renderer picks the combination
    /// for the block position; choice `0` is the state's own model.
    pub fn variant_models(
        &self,
        full_name: &str,
        props: &BTreeMap<String, String>,
        cache_key: &str,
    ) -> Option<VariantModels> {
        let (ns, raw_name) = split_ns(full_name);
        let clean_name = raw_name.strip_prefix("clip_").unwrap_or(raw_name);
        if matches!(clean_name, "water" | "lava") {
            return None;
        }
        let (multipart, groups) = self.blockstate_groups(ns, raw_name, clean_name, props);
        let weights: Vec<Vec<u32>> = groups
            .iter()
            .filter(|group| group.len() > 1)
            .take(MAX_CHOICE_POINTS)
            .map(|group| group.iter().take(255).map(|a| a.weight.max(1)).collect())
            .collect();
        if weights.is_empty() {
            return None;
        }
        // Bake combinations of the choice points up front: rendering then only
        // picks the pre-baked model for the block position, with no per-block work
        // at load. Only the first combinations are baked (fire, with hundreds, is
        // still varied); the rest of the positions keep the first variant.
        // Beyond the guard the state keeps its first variant everywhere.
        let total: usize = weights
            .iter()
            .map(|w| w.len())
            .fold(1usize, |a, b| a.saturating_mul(b));
        if total > MAX_VARIANT_STATES {
            return None;
        }
        let mut combos = FxHashMap::default();
        let mut index = vec![0usize; weights.len()];
        for _ in 0..total.min(MAX_BAKED_COMBOS) {
            let mut packed = 0u64;
            for (point, choice) in index.iter().enumerate() {
                packed |= (*choice as u64) << (8 * point);
            }
            if packed != 0
                && let Some(model) = self.resolve_model_variant(
                    full_name,
                    props,
                    &format!("{cache_key}#v{packed:x}"),
                    packed,
                )
            {
                combos.insert(packed, model);
            }
            let mut carry = true;
            for (slot, radix) in index.iter_mut().zip(weights.iter().map(|w| w.len())) {
                if !carry {
                    break;
                }
                *slot += 1;
                if *slot >= radix {
                    *slot = 0;
                } else {
                    carry = false;
                }
            }
            if carry {
                break;
            }
        }
        Some(VariantModels {
            plan: VariantPlan { multipart, weights },
            combos,
        })
    }

    /// Blockstate entries that apply to `props`: one group per matching variant or
    /// multipart part. A group with several entries is a weighted random choice.
    fn blockstate_groups(
        &self,
        ns: &str,
        raw_name: &str,
        clean_name: &str,
        props: &BTreeMap<String, String>,
    ) -> (bool, Vec<Vec<RawVariantApply>>) {
        self.blockstate_groups_inner(ns, raw_name, clean_name, props)
    }

    fn blockstate_groups_inner(
        &self,
        ns: &str,
        raw_name: &str,
        clean_name: &str,
        props: &BTreeMap<String, String>,
    ) -> (bool, Vec<Vec<RawVariantApply>>) {
        let cache_key = format!("{ns}\0{raw_name}\0{clean_name}\0{props:?}");
        if let Some(cached) = self
            .groups_cache
            .read()
            .ok()
            .and_then(|cache| cache.get(&cache_key).cloned())
        {
            let (multipart, groups) = cached.as_ref();
            return (*multipart, groups.clone());
        }
        let mut groups = Vec::new();
        let mut multipart = false;
        // Exact resolution by namespace and path: never fall back to another
        // mod's blockstate (previously `minecraft:<name>` was tried here and a
        // mod block could render with the wrong mod's model).
        if let Some(bs) = self
            .blockstate(ns, raw_name)
            .or_else(|| self.blockstate(ns, clean_name))
        {
            if !bs.variants.is_empty() {
                groups.extend(pick_variant(&bs.variants, props).filter(|g| !g.is_empty()));
            } else if !bs.multipart.is_empty() {
                multipart = true;
                for part in &bs.multipart {
                    if match_when(part.when.as_ref(), props) {
                        let group = decode_applies(&part.apply);
                        if !group.is_empty() {
                            groups.push(group);
                        }
                    }
                }
            }
        }
        if let Ok(mut cache) = self.groups_cache.write() {
            cache.insert(cache_key, Arc::new((multipart, groups.clone())));
        }
        (multipart, groups)
    }

    fn build_baked_model(
        &self,
        full_name: &str,
        props: &BTreeMap<String, String>,
        choices: &[u8],
    ) -> Option<BakedModel> {
        self.build_baked_model_inner(full_name, props, choices)
    }

    fn build_baked_model_inner(
        &self,
        full_name: &str,
        props: &BTreeMap<String, String>,
        choices: &[u8],
    ) -> Option<BakedModel> {
        let (ns, raw_name) = split_ns(full_name);
        let clean_name = raw_name.strip_prefix("clip_").unwrap_or(raw_name);
        let light_level = block_light_level(clean_name, props);
        let is_emissive = is_fullbright_material(clean_name);

        if clean_name == "water" || clean_name == "lava" {
            return self.build_fluid_model(clean_name, props);
        }

        let mut point = 0;
        let mut applies: Vec<RawVariantApply> = self
            .blockstate_groups(ns, raw_name, clean_name, props)
            .1
            .into_iter()
            .map(|group| take_choice(group, choices, &mut point))
            .collect();
        if applies.is_empty() {
            let direct = format!("{ns}:block/{clean_name}");
            if self.model(&direct).is_some() {
                applies.push(RawVariantApply {
                    model: direct,
                    x: 0,
                    y: 0,
                    uvlock: false,
                    weight: 1,
                });
            }
        }

        let force_translucent = is_translucent_name(clean_name);
        let mut elements = Vec::new();
        let mut tris = Vec::new();
        let mut particle_tex: Option<Arc<TexImage>> = None;
        // True once any apply referenced a model file that exists in the pack.
        let mut model_file_found = false;
        // A `fusion:model` apply that baked no geometry (missing parent or textures).
        let mut fusion_unresolved = false;

        for app in &applies {
            let Some(resolved) = self.resolve_apply(&app.model, app.x, app.y) else {
                continue;
            };
            model_file_found = true;
            let (elements_before, tris_before) = (elements.len(), tris.len());
            if particle_tex.is_none()
                && let Some(p_ref) = resolved.textures.get("particle")
            {
                let tex_ref = resolve_tex_ref(p_ref, &resolved.textures);
                if !tex_ref.is_empty() {
                    particle_tex = self.texture(&tex_ref);
                }
            }
            for re in &resolved.raw_elems {
                if let Some(be) = self.bake_element(
                    re,
                    &resolved.textures,
                    app.x,
                    app.y,
                    app.uvlock,
                    clean_name,
                    force_translucent,
                    is_emissive,
                ) {
                    elements.push(be);
                }
            }
            tris.extend(self.bake_tris(&resolved, force_translucent, is_emissive));
            if resolved.fusion && elements.len() == elements_before && tris.len() == tris_before {
                fusion_unresolved = true;
            }
        }

        // Builtin/entity blocks (chests, signs, banners, beds, skulls, shulker boxes, pots)
        // have no JSON `elements` in vanilla Minecraft; synthesize authentic geometry using their
        // particle or real block texture so maps don't lose props.
        if elements.is_empty() && tris.is_empty() {
            elements = self.build_builtin_entity_elements(clean_name, props, particle_tex);
        }

        if elements.is_empty() && tris.is_empty() {
            // A matched model file with no bakeable geometry (an `air` parent,
            // an intentionally blank model, an empty variant) is invisible in
            // the client too. Only a completely missing model is a fallback.
            if model_file_found {
                return Some(BakedModel {
                    elements: Vec::new(),
                    tris: Vec::new(),
                    invisible: true,
                    full_opaque: false,
                    occludes: false,
                    is_full_cube: false,
                    transparent: false,
                    is_water: false,
                    cull_same_neighbor: false,
                    cullface_dirs: 0,
                    fusion_unresolved,
                    light_level,
                });
            }
            return None;
        }

        let mut is_full_cube = false;
        let mut full_opaque = false;
        let mut transparent = force_translucent;

        for e in &elements {
            for f in &e.faces {
                if f.present && (f.translucent || f.tex.as_ref().is_some_and(|t| t.has_transparent))
                {
                    transparent = true;
                }
            }
        }
        for t in &tris {
            if t.translucent || t.tex.as_ref().is_some_and(|t| t.has_transparent) {
                transparent = true;
            }
        }

        if elements.len() == 1 && !elements[0].has_rot {
            let b = &elements[0].box_aabb;
            if approx_eq(b.min_x, 0.0)
                && approx_eq(b.min_y, 0.0)
                && approx_eq(b.min_z, 0.0)
                && approx_eq(b.max_x, 1.0)
                && approx_eq(b.max_y, 1.0)
                && approx_eq(b.max_z, 1.0)
            {
                is_full_cube = true;
                let all_present = elements[0].faces.iter().all(|f| f.present);
                if all_present && !transparent {
                    full_opaque = true;
                }
            }
        }
        let mut occludes = full_opaque
            || elements.iter().any(|e| {
                let b = &e.box_aabb;
                !e.has_rot
                    && [b.min_x, b.min_y, b.min_z]
                        .iter()
                        .all(|&v| approx_eq(v, 0.0))
                    && [b.max_x, b.max_y, b.max_z]
                        .iter()
                        .all(|&v| approx_eq(v, 1.0))
                    && e.faces.iter().all(|f| {
                        f.present
                            && !f.translucent
                            && f.tex.as_ref().is_some_and(|t| !t.has_transparent)
                    })
            });
        if is_leaves_name(clean_name) || force_translucent {
            full_opaque = false;
            occludes = false;
            transparent = true;
        }
        let cullface_dirs = elements.iter().fold(0u8, |mask, e| {
            e.faces
                .iter()
                .filter(|f| f.present)
                .filter_map(|f| f.cullface)
                .fold(mask, |mask, dir| mask | 1 << dir)
        });

        Some(BakedModel {
            elements,
            tris,
            invisible: false,
            full_opaque,
            occludes,
            is_full_cube,
            transparent,
            is_water: false,
            cull_same_neighbor: force_translucent,
            cullface_dirs,
            fusion_unresolved: false,
            light_level,
        })
    }

    /// Still and flowing textures of water or lava; `None` when the pack has no still texture.
    pub fn fluid_textures(&self, lava: bool) -> Option<FluidTextures> {
        let (still, flow) = if lava {
            ("minecraft:block/lava_still", "minecraft:block/lava_flow")
        } else {
            ("minecraft:block/water_still", "minecraft:block/water_flow")
        };
        let still = self.texture(still)?;
        let flow = self.texture(flow).unwrap_or_else(|| still.clone());
        Some(FluidTextures { still, flow })
    }

    fn build_fluid_model(
        &self,
        name: &str,
        props: &BTreeMap<String, String>,
    ) -> Option<BakedModel> {
        let is_water = name == "water";
        let tex_ref = if is_water {
            "minecraft:block/water_still"
        } else {
            "minecraft:block/lava_still"
        };
        let tex = self.texture(tex_ref)?;
        let tint = if is_water {
            [0.247, 0.463, 0.894] // plains water #3f76e4
        } else {
            [1.0, 1.0, 1.0]
        };
        // Flowing water/lava level 0..7 reduces height; level >= 8 is falling (full 1.0).
        let level: i32 = props.get("level").and_then(|s| s.parse().ok()).unwrap_or(0);
        let top_y = if level >= 8 {
            1.0
        } else {
            ((8 - level).max(1) as f64 / 9.0).min(0.875)
        };
        let face = BakedFace {
            present: true,
            tex: Some(tex),
            u0: 0.0,
            v0: 0.0,
            u1: 1.0,
            v1: 1.0,
            uv_rot: 0,
            tint,
            tint_index: None,
            tint_kind: Default::default(),
            shade: is_water,
            translucent: is_water,
            emissive: !is_water,
            cullface: None,
        };
        let box_aabb = Aabb::new(0.0, 0.0, 0.0, 1.0, top_y, 1.0);
        let elem = BakedElement {
            box_aabb,
            faces: std::array::from_fn(|_| face.clone()),
            has_rot: false,
            inv_mat: Affine3x4::IDENTITY,
            fwd_rot: Mat3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            bounds: box_aabb,
            single_sided: false,
        };
        Some(BakedModel {
            elements: vec![elem],
            tris: Vec::new(),
            invisible: false,
            full_opaque: false,
            occludes: false,
            is_full_cube: false,
            transparent: is_water,
            is_water,
            cull_same_neighbor: true,
            cullface_dirs: 0,
            fusion_unresolved: false,
            light_level: if is_water { 0 } else { 15 },
        })
    }

    fn build_builtin_entity_elements(
        &self,
        name: &str,
        props: &BTreeMap<String, String>,
        particle_tex: Option<Arc<TexImage>>,
    ) -> Vec<BakedElement> {
        let facing = props.get("facing").map(String::as_str).unwrap_or("north");
        let y_rot = match facing {
            "south" => 180,
            "west" => 270,
            "east" => 90,
            _ => 0,
        };

        let make_box = |from: [f64; 3], to: [f64; 3], tex: Arc<TexImage>, y_deg: i32| {
            let mut b = Aabb::new(
                from[0] / 16.0,
                from[1] / 16.0,
                from[2] / 16.0,
                to[0] / 16.0,
                to[1] / 16.0,
                to[2] / 16.0,
            );
            let mut faces: [BakedFace; 6] = std::array::from_fn(|fi| {
                let (u0, v0, u1, v1) = compute_face_uv(fi, from, to, None);
                BakedFace {
                    present: true,
                    tex: Some(tex.clone()),
                    u0,
                    v0,
                    u1,
                    v1,
                    uv_rot: 0,
                    tint: [1.0, 1.0, 1.0],
                    tint_index: None,
                    tint_kind: Default::default(),
                    shade: true,
                    translucent: tex.has_translucent,
                    emissive: false,
                    cullface: None,
                }
            });
            if y_deg != 0 {
                (b, faces) = rotate_axis_y90(b, faces, y_deg / 90, false);
            }
            BakedElement {
                box_aabb: b,
                faces,
                has_rot: false,
                inv_mat: Affine3x4::IDENTITY,
                fwd_rot: Mat3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
                bounds: b,
                single_sided: false,
            }
        };

        if name.contains("chest") {
            let tex = particle_tex
                .or_else(|| self.texture("minecraft:block/oak_planks"))
                .or_else(|| self.texture("minecraft:block/obsidian"));
            if let Some(t) = tex {
                return vec![make_box([1.0, 0.0, 1.0], [15.0, 14.0, 15.0], t, y_rot)];
            }
        } else if let Some(sign) = SignGeometry::from_state(name, props) {
            let wood_name = ["_wall_hanging_sign", "_hanging_sign", "_wall_sign", "_sign"]
                .into_iter()
                .find_map(|suffix| name.strip_suffix(suffix))
                .unwrap_or("oak");
            if let Some(wood) = self
                .texture(&format!("minecraft:block/{wood_name}_planks"))
                .or(particle_tex)
                .or_else(|| self.texture("minecraft:block/oak_planks"))
            {
                let chain = Arc::new(TexImage {
                    mips: Default::default(),
                    w: 1,
                    h: 1,
                    pix: vec![Texel {
                        r: 68,
                        g: 64,
                        b: 59,
                        a: 255,
                    }],
                    has_transparent: false,
                    has_translucent: false,
                });
                return sign.elements(props, wood, chain);
            }
        } else if let Some(color) = name
            .strip_suffix("_bed")
            .filter(|color| DYE_COLORS.contains(color))
        {
            let wool = self
                .texture(&format!("minecraft:block/{color}_wool"))
                .or(particle_tex);
            if let Some(t) = wool {
                return vec![make_box([0.0, 3.0, 0.0], [16.0, 9.0, 16.0], t, y_rot)];
            }
        } else if name.ends_with("_wall_banner") {
            let color = name.strip_suffix("_wall_banner").unwrap_or("white");
            if let Some(t) = self
                .texture(&format!("minecraft:block/{color}_wool"))
                .or(particle_tex)
            {
                return vec![make_box([1.0, 0.0, 14.5], [15.0, 16.0, 16.0], t, y_rot)];
            }
        } else if name.ends_with("_banner") {
            let color = name.strip_suffix("_banner").unwrap_or("white");
            if let Some(t) = self
                .texture(&format!("minecraft:block/{color}_wool"))
                .or(particle_tex)
            {
                return vec![make_box([1.0, 0.0, 7.25], [15.0, 16.0, 8.75], t, y_rot)];
            }
        } else if name.contains("shulker_box") {
            let color = name.strip_suffix("_shulker_box").unwrap_or("purple");
            if let Some(t) = self
                .texture(&format!("minecraft:block/{color}_concrete"))
                .or(particle_tex)
            {
                return vec![make_box([0.0, 0.0, 0.0], [16.0, 16.0, 16.0], t, 0)];
            }
        } else if name.ends_with("_head") || name.ends_with("_skull") {
            if let Some(t) = particle_tex.or_else(|| self.texture("minecraft:block/soul_sand")) {
                return vec![make_box([4.0, 0.0, 4.0], [12.0, 8.0, 12.0], t, y_rot)];
            }
        } else if name == "decorated_pot"
            && let Some(t) = particle_tex.or_else(|| self.texture("minecraft:block/terracotta"))
        {
            return vec![make_box([1.0, 0.0, 1.0], [15.0, 16.0, 15.0], t, 0)];
        }
        Vec::new()
    }

    fn resolve_apply(&self, model_ref: &str, bs_x: i32, bs_y: i32) -> Option<ResolvedApply> {
        let leaf = self.model(model_ref)?;
        if is_composite_loader(leaf.loader.as_deref()) {
            let mut out = ResolvedApply {
                raw_elems: Vec::new(),
                obj_meshes: Vec::new(),
                textures: leaf.textures.clone(),
                fusion: false,
            };
            for child in leaf.children.values() {
                let Some(child_ref) = child.model.as_deref() else {
                    continue;
                };
                if is_custom_mesh_loader(child.loader.as_deref()) {
                    if let Some(mesh) = self.load_obj_mesh(child_ref) {
                        for (k, v) in &child.textures {
                            out.textures.entry(k.clone()).or_insert_with(|| v.clone());
                        }
                        out.obj_meshes.push(mesh);
                    }
                    continue;
                }
                let (elems, textures) = self.resolve_model_chain(child_ref);
                for (k, v) in &child.textures {
                    out.textures.entry(k.clone()).or_insert_with(|| v.clone());
                }
                for (k, v) in textures {
                    out.textures.entry(k).or_insert(v);
                }
                out.raw_elems.extend(elems);
            }
            let m_bs = blockstate_y_mat(bs_y).mul(&blockstate_x_mat(bs_x));
            for mesh in &mut out.obj_meshes {
                mesh.apply(&m_bs);
            }
            return Some(out);
        }
        let (raw_elems, mut textures) = self.resolve_model_chain(model_ref);
        let fusion = is_fusion_loader(leaf.loader.as_deref());
        if fusion {
            for tex in textures.values_mut() {
                if !tex.starts_with('#') && !tex.ends_with(FIRST_TILE) {
                    tex.push_str(FIRST_TILE);
                }
            }
        }
        Some(ResolvedApply {
            raw_elems,
            obj_meshes: Vec::new(),
            textures,
            fusion,
        })
    }

    fn load_obj_mesh(&self, model_ref: &str) -> Option<ObjMesh> {
        let (ns, path) = split_ns(model_ref);
        // Custom mesh refs already carry their path (`models/block/foo.obj`);
        // plain model refs resolve under `models/` with a `.json` suffix.
        let key = if path.ends_with(".obj") {
            format!("assets/{ns}/{path}")
        } else {
            format!("assets/{ns}/models/{path}.json")
        };
        let raw = self.read_file(&key)?;
        parse_obj_mesh(&raw)
    }

    fn bake_tris(
        &self,
        resolved: &ResolvedApply,
        force_translucent: bool,
        emissive: bool,
    ) -> Vec<BakedTri> {
        let mut out = Vec::new();
        for mesh in &resolved.obj_meshes {
            for face in &mesh.faces {
                // Composite children key textures by material name, with and
                // without the `#` prefix (`usemtl m_...` vs `"#m_..."`).
                let tex_ref = resolved
                    .textures
                    .get(&face.material)
                    .or_else(|| resolved.textures.get(&format!("#{}", face.material)))
                    .map(|r| resolve_tex_ref(r, &resolved.textures))
                    .filter(|r| !r.is_empty())
                    .or_else(|| face.material.contains(':').then(|| face.material.clone()));
                let Some(tex_ref) = tex_ref else { continue };
                let Some(tex) = self.texture(&tex_ref) else {
                    continue;
                };
                let translucent = force_translucent || tex.has_translucent;
                for tri in face.tris() {
                    let [v0, v1, v2] = tri;
                    out.push(BakedTri {
                        v0: mesh.verts[v0.0],
                        v1: mesh.verts[v1.0],
                        v2: mesh.verts[v2.0],
                        uv0: mesh.uvs[v0.1],
                        uv1: mesh.uvs[v1.1],
                        uv2: mesh.uvs[v2.1],
                        n: face.normal,
                        tex: Some(tex.clone()),
                        tint: [1.0, 1.0, 1.0],
                        shade: !emissive,
                        translucent,
                        emissive,
                    });
                }
            }
        }
        out
    }

    fn resolve_model_chain(&self, model_ref: &str) -> (Vec<RawElement>, FxHashMap<String, String>) {
        let mut chain = Vec::new();
        let mut cur = model_ref.to_owned();
        for _ in 0..16 {
            let Some(m) = self.model(&cur) else {
                break;
            };
            let parent = m.parent.clone();
            chain.push(m);
            match parent {
                Some(p) if !p.is_empty() && !p.starts_with("builtin/") => cur = p,
                _ => break,
            }
        }
        let mut textures = FxHashMap::default();
        let mut elements = Vec::new();
        // Walk from root parent down to leaf so child overrides textures and elements.
        for m in chain.iter().rev() {
            for (k, v) in &m.textures {
                textures.insert(k.clone(), v.clone());
            }
            if !m.elements.is_empty() {
                elements = m.elements.clone();
            }
        }
        (elements, textures)
    }

    #[allow(clippy::too_many_arguments)]
    fn bake_element(
        &self,
        re: &RawElement,
        textures: &FxHashMap<String, String>,
        bs_x: i32,
        bs_y: i32,
        uvlock: bool,
        short_name: &str,
        force_translucent: bool,
        emissive: bool,
    ) -> Option<BakedElement> {
        let mut x0 = re.from[0] / 16.0;
        let mut y0 = re.from[1] / 16.0;
        let mut z0 = re.from[2] / 16.0;
        let mut x1 = re.to[0] / 16.0;
        let mut y1 = re.to[1] / 16.0;
        let mut z1 = re.to[2] / 16.0;
        if x0 > x1 {
            std::mem::swap(&mut x0, &mut x1);
        }
        if y0 > y1 {
            std::mem::swap(&mut y0, &mut y1);
        }
        if z0 > z1 {
            std::mem::swap(&mut z0, &mut z1);
        }
        const EPS: f64 = 1e-4;
        if x1 - x0 < EPS {
            x0 -= EPS * 0.5;
            x1 += EPS * 0.5;
        }
        if y1 - y0 < EPS {
            y0 -= EPS * 0.5;
            y1 += EPS * 0.5;
        }
        if z1 - z0 < EPS {
            z0 -= EPS * 0.5;
            z1 += EPS * 0.5;
        }

        let elem_shade = re.shade.unwrap_or(true);
        let mut faces: [BakedFace; 6] = Default::default();
        let mut any_face = false;

        for (fname, rf) in &re.faces {
            let Some(fi) = face_index(fname) else {
                continue;
            };
            let tex_ref = resolve_tex_ref(&rf.texture, textures);
            if tex_ref.is_empty() {
                continue;
            }
            let Some(tex) = self.texture(&tex_ref) else {
                continue;
            };
            let (u0, v0, u1, v1) = compute_face_uv(fi, re.from, re.to, rf.uv.as_deref());
            let (tint_kind, tint) = if rf.tintindex.is_some_and(|i| i >= 0) {
                TintKind::for_block(short_name)
            } else {
                (TintKind::None, [1.0, 1.0, 1.0])
            };
            let translucent = force_translucent || tex.has_translucent;
            faces[fi] = BakedFace {
                present: true,
                tex: Some(tex),
                u0,
                v0,
                u1,
                v1,
                uv_rot: rf.rotation.rem_euclid(360) as u16,
                tint,
                tint_index: rf.tintindex,
                tint_kind,
                shade: elem_shade && !emissive,
                translucent,
                emissive,
                cullface: rf.cullface.as_deref().and_then(face_index).map(|c| c as u8),
            };
            any_face = true;
        }
        if !any_face {
            return None;
        }

        let bs_x = bs_x.rem_euclid(360);
        let bs_y = bs_y.rem_euclid(360);
        let has_elem_rot = re.rotation.as_ref().is_some_and(|r| r.angle.abs() > 1e-4);

        if !has_elem_rot {
            let mut box_aabb = Aabb::new(x0, y0, z0, x1, y1, z1);
            if bs_x != 0 {
                (box_aabb, faces) = rotate_axis_x90(box_aabb, faces, bs_x / 90, uvlock);
            }
            if bs_y != 0 {
                (box_aabb, faces) = rotate_axis_y90(box_aabb, faces, bs_y / 90, uvlock);
            }
            return Some(BakedElement {
                box_aabb,
                faces,
                has_rot: false,
                inv_mat: Affine3x4::IDENTITY,
                fwd_rot: Mat3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
                bounds: box_aabb,
                single_sided: false,
            });
        }

        let rot = re.rotation.as_ref()?;
        let m_elem = elem_rotation_mat(rot);
        let m_bs = blockstate_y_mat(bs_y).mul(&blockstate_x_mat(bs_x));
        // Variant rotation applies to whole baked quads in the client, so the
        // blockstate permutation of facings (with the same uvlock handling as
        // the rotation-free path above) runs first, and the element rotation
        // is conjugated into the permuted frame: fwd = m_bs * m_elem.
        let raw_box = Aabb::new(x0, y0, z0, x1, y1, z1);
        let faces = permute_faces(faces, bs_x, bs_y, uvlock);
        let m_bs_inv = blockstate_x_mat(-bs_x).mul(&blockstate_y_mat(-bs_y));
        // m_bs * m_elem * m_bs^-1 * m_bs: element rotation first, variant after.
        let fwd = m_bs.mul(&m_elem).mul(&m_bs_inv).mul(&m_bs);
        let inv = fwd.invert()?;
        let bounds = raw_box.transform(&fwd);
        Some(BakedElement {
            box_aabb: raw_box,
            faces,
            has_rot: true,
            inv_mat: inv,
            fwd_rot: Affine3x4::normal_matrix_from_inverse(&inv),
            bounds,
            single_sided: false,
        })
    }
}

// --- Vanilla bitmap font (`assets/minecraft/font/*.json`) ---

/// One provider bitmap cell: shared texture plus the cell rect and metrics.
#[derive(Debug, Clone)]
pub struct FontGlyph {
    pub tex: Arc<TexImage>,
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    pub advance: f32,
    pub ascent: f32,
    /// Font pixels per texel: provider `height` / cell height (unifont 0.5).
    pub scale: f32,
}

/// Vanilla `default.json` font: ordered provider merge of bitmap glyphs,
/// `space` advances, and `unihex` fallback (skipped when the pack has no data).
#[derive(Debug, Default)]
pub struct FontPack {
    pub glyphs: FxHashMap<char, FontGlyph>,
    pub spaces: FxHashMap<char, f32>,
    pub translations: FxHashMap<String, String>,
    /// `unihex` tables in provider order, decoded per glyph on first use: the
    /// full unifont has ~57k glyphs and costs >100 MB decoded up front.
    unihex: Vec<UnihexTable>,
    unihex_cache: RwLock<FxHashMap<char, Option<FontGlyph>>>,
}

/// Raw `.hex` text plus the byte range of each glyph's bitmap digits.
#[derive(Debug, Default)]
struct UnihexTable {
    text: String,
    rows: FxHashMap<char, (u32, u32)>,
}

impl FontPack {
    /// Whether `ch` has a glyph: a bitmap provider or an indexed unihex row.
    pub fn has_glyph(&self, ch: char) -> bool {
        self.glyphs.contains_key(&ch) || self.unihex.iter().any(|t| t.rows.contains_key(&ch))
    }

    /// Bitmap glyphs win; unihex rows are the fallback (vanilla lists unifont
    /// after the bitmap providers).
    pub fn glyph(&self, ch: char) -> Option<FontGlyph> {
        if let Some(g) = self.glyphs.get(&ch) {
            return Some(g.clone());
        }
        if self.unihex.is_empty() {
            return None;
        }
        if let Some(hit) = self
            .unihex_cache
            .read()
            .ok()
            .and_then(|m| m.get(&ch).cloned())
        {
            return hit;
        }
        let glyph = self.unihex.iter().find_map(|t| {
            let &(a, b) = t.rows.get(&ch)?;
            decode_hex_glyph(&t.text[a as usize..b as usize])
        });
        if let Ok(mut m) = self.unihex_cache.write() {
            m.insert(ch, glyph.clone());
        }
        glyph
    }
}

impl AssetPack {
    pub fn font(&self) -> Option<Arc<FontPack>> {
        self.font_for("minecraft:default")
    }

    /// Non-default JSON font (`minecraft:alt`, `minecraft:uniform`,
    /// `minecraft:illageralt`, ...), loaded on demand and cached per id.
    /// `None` means the pack has no such font: the caller falls back to the
    /// default font, as vanilla does for missing font ids.
    pub fn font_for(&self, id: &str) -> Option<Arc<FontPack>> {
        let (ns, name) = split_ns(id);
        let name = name.strip_suffix(".json").unwrap_or(name);
        let root = format!("assets/{ns}/font/{name}.json");
        if let Some(hit) = self.font_memo.read().ok()?.get(&root).cloned() {
            return hit;
        }
        let built = self.load_font_pack_from(&root).map(Arc::new);
        if let Ok(mut w) = self.font_memo.write() {
            w.insert(root, built.clone());
        }
        built
    }

    fn load_font_pack_from(&self, root: &str) -> Option<FontPack> {
        let mut pack = FontPack::default();
        let mut visited = rustc_hash::FxHashSet::default();
        // Queue (not a stack): vanilla resolves `reference` providers in
        // document order, and glyph lookup is first-provider-wins, so the
        // pop order must match the push order (space, then bitmaps, then
        // unifont fallback). A LIFO stack would invert that and let unifont
        // shadow the bitmap glyphs whenever the hex file is present.
        let mut queue = vec![root.to_owned()];
        let mut head = 0;
        let mut any = false;
        while head < queue.len() {
            let path = queue[head].clone();
            head += 1;
            if !visited.insert(path.clone()) {
                continue;
            }
            let Some(raw) = self.read_file(&path) else {
                continue;
            };
            let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&raw) else {
                continue;
            };
            let Some(providers) = doc.get("providers").and_then(|p| p.as_array()) else {
                continue;
            };
            any = true;
            for p in providers {
                let Some(obj) = p.as_object() else {
                    continue;
                };
                match obj.get("type").and_then(|t| t.as_str()) {
                    Some("reference") => {
                        if obj
                            .get("filter")
                            .and_then(|f| f.get("uniform"))
                            .and_then(|u| u.as_bool())
                            .unwrap_or(false)
                        {
                            continue;
                        }
                        if let Some(id) = obj.get("id").and_then(|i| i.as_str()) {
                            let (ns, fp) = split_ns(id);
                            queue.push(format!("assets/{ns}/font/{fp}.json"));
                        }
                    }
                    Some("space") => {
                        if let Some(adv) = obj.get("advances").and_then(|a| a.as_object()) {
                            for (ch, w) in adv {
                                let mut cs = ch.chars();
                                if let (Some(c), None) = (cs.next(), cs.next())
                                    && let Some(w) = w.as_f64()
                                {
                                    pack.spaces.entry(c).or_insert(w as f32);
                                }
                            }
                        }
                    }
                    Some("bitmap") => {
                        self.load_bitmap_provider(obj, &mut pack);
                    }
                    Some("unihex") => {
                        self.load_unihex_provider(obj, &mut pack);
                    }
                    _ => {}
                }
            }
        }
        if let Some(raw) = self.read_file("assets/minecraft/lang/en_us.json") {
            pack.translations = serde_json::from_slice(&raw).unwrap_or_default();
        }
        if any { Some(pack) } else { None }
    }

    fn load_bitmap_provider(
        &self,
        obj: &serde_json::Map<String, serde_json::Value>,
        pack: &mut FontPack,
    ) {
        let Some(file) = obj.get("file").and_then(|f| f.as_str()) else {
            return;
        };
        let (ns, fp) = split_ns(file);
        // Vanilla `file` ids already carry the `.png` suffix (e.g.
        // `minecraft:font/ascii.png`); only add it when missing.
        let key = if fp.ends_with(".png") {
            format!("assets/{ns}/textures/{fp}")
        } else {
            format!("assets/{ns}/textures/{fp}.png")
        };
        let Some(raw) = self.read_file(&key) else {
            return;
        };
        let Some(tex) = decode_png_raw(&raw, false) else {
            return;
        };
        let chars = obj
            .get("chars")
            .and_then(|c| c.as_array())
            .cloned()
            .unwrap_or_default();
        if chars.is_empty() {
            return;
        }
        let rows = chars.len();
        let cols = chars
            .iter()
            .filter_map(|r| r.as_str())
            .map(|r| r.chars().count())
            .max()
            .unwrap_or(0);
        if cols == 0 || tex.w == 0 || tex.h == 0 {
            return;
        }
        let ascent = obj.get("ascent").and_then(|a| a.as_f64()).unwrap_or(7.0) as f32;
        let height = obj.get("height").and_then(|a| a.as_f64()).unwrap_or(8.0);
        let tex = Arc::new(tex);
        let cell_w = tex.w / cols;
        let cell_h = tex.h / rows;
        // Vanilla advance: rightmost inked column (1-based) scaled by
        // height/cell-height, rounded, plus 1px. Leading empties count.
        let pixel_scale = if cell_h > 0 {
            height / cell_h as f64
        } else {
            1.0
        };
        for (r, row) in chars.iter().enumerate() {
            let Some(s) = row.as_str() else {
                continue;
            };
            for (c, ch) in s.chars().enumerate() {
                if ch == '\0' {
                    continue;
                }
                let u0 = c as f32 / cols as f32;
                let v0 = r as f32 / rows as f32;
                let mut ink_w = 0usize;
                'scan: for x in (0..cell_w).rev() {
                    for y in 0..cell_h {
                        let t = &tex.pix[(r * cell_h + y) * tex.w + c * cell_w + x];
                        if t.a > 0 && (t.r > 0 || t.g > 0 || t.b > 0) {
                            ink_w = x + 1;
                            break 'scan;
                        }
                    }
                }
                let advance = (0.5 + ink_w as f64 * pixel_scale).floor() as f32 + 1.0;
                pack.glyphs.entry(ch).or_insert(FontGlyph {
                    tex: tex.clone(),
                    u0,
                    v0,
                    u1: (c + 1) as f32 / cols as f32,
                    v1: (r + 1) as f32 / rows as f32,
                    advance,
                    ascent,
                    scale: pixel_scale as f32,
                });
            }
        }
    }

    fn load_unihex_provider(
        &self,
        obj: &serde_json::Map<String, serde_json::Value>,
        pack: &mut FontPack,
    ) {
        let Some(hex_file) = obj.get("hex_file").and_then(|f| f.as_str()) else {
            return;
        };
        let (ns, fp) = split_ns(hex_file);
        if fp.ends_with(".zip") {
            const MAX_HEX_BYTES: u64 = 12 << 20;
            let Some(raw) = self.read_file(&format!("assets/{ns}/{fp}")) else {
                return;
            };
            let Ok(mut zip) = ZipArchive::new(Cursor::new(raw)) else {
                return;
            };
            let mut used = 0;
            for i in 0..zip.len() {
                let Ok(mut entry) = zip.by_index(i) else {
                    continue;
                };
                if !entry.name().ends_with(".hex") || entry.size() > MAX_HEX_BYTES - used {
                    continue;
                }
                let mut text = String::new();
                used += entry.size();
                if entry.read_to_string(&mut text).is_ok() {
                    Self::index_hex_glyphs(text, pack);
                }
            }
            return;
        }
        let suffix = if fp.ends_with(".hex") { "" } else { ".hex" };
        if let Some(raw) = self.read_file(&format!("assets/{ns}/font/{fp}{suffix}")) {
            Self::index_hex_glyphs(String::from_utf8_lossy(&raw).into_owned(), pack);
        }
    }

    fn index_hex_glyphs(text: String, pack: &mut FontPack) {
        let mut rows = FxHashMap::default();
        let mut at = 0usize;
        for line in text.split_inclusive('\n') {
            let start = at;
            at += line.len();
            let Some((cp, bits)) = line.split_once(':') else {
                continue;
            };
            let Some(ch) = u32::from_str_radix(cp, 16).ok().and_then(char::from_u32) else {
                continue;
            };
            let a = start + cp.len() + 1;
            rows.entry(ch)
                .or_insert((a as u32, (a + bits.len()) as u32));
        }
        if !rows.is_empty() {
            pack.unihex.push(UnihexTable { text, rows });
        }
    }
}

/// One unihex row's bitmap digits (8/16/24/32 px wide, 16 px tall) as a
/// trimmed white-on-transparent glyph.
fn decode_hex_glyph(bits: &str) -> Option<FontGlyph> {
    let bits = bits.trim();
    let w = match bits.len() {
        32 => 8,
        64 => 16,
        96 => 24,
        128 => 32,
        _ => return None,
    };
    if !bits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut ink = Vec::with_capacity(w * 16);
    for byte in bits.as_bytes().as_chunks::<2>().0 {
        let value = u8::from_str_radix(std::str::from_utf8(byte.as_slice()).ok()?, 16).ok()?;
        ink.extend((0..8).map(|bit| value & (0x80 >> bit) != 0));
    }
    let has_col = |x| (0..16).any(|row| ink[row * w + x]);
    let left = (0..w).find(|&x| has_col(x)).unwrap_or(0);
    let right = (0..w).rfind(|&x| has_col(x)).unwrap_or(w - 1);
    let mut pix = Vec::with_capacity((right + 1 - left) * 16);
    for row in ink.chunks_exact(w) {
        pix.extend(row[left..=right].iter().map(|&on| Texel {
            r: 255,
            g: 255,
            b: 255,
            a: if on { 255 } else { 0 },
        }));
    }
    let w = right + 1 - left;
    Some(FontGlyph {
        tex: Arc::new(TexImage {
            mips: Default::default(),
            w,
            h: 16,
            pix,
            has_transparent: true,
            has_translucent: false,
        }),
        u0: 0.0,
        v0: 0.0,
        u1: 1.0,
        v1: 1.0,
        advance: w as f32 * 0.5 + 1.0,
        ascent: 7.0,
        scale: 0.5,
    })
}

// --- JSON schemas ---

#[derive(Debug, Deserialize)]
struct RawBlockstate {
    #[serde(default)]
    variants: FxHashMap<String, serde_json::Value>,
    #[serde(default)]
    multipart: Vec<RawMultipart>,
}

#[derive(Debug, Deserialize)]
struct RawMultipart {
    #[serde(default)]
    when: Option<serde_json::Value>,
    apply: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
struct RawVariantApply {
    model: String,
    #[serde(default)]
    x: i32,
    #[serde(default)]
    y: i32,
    #[serde(default)]
    uvlock: bool,
    /// Relative chance among the entries of a variant array.
    #[serde(default = "one_weight")]
    weight: u32,
}

fn one_weight() -> u32 {
    1
}

#[derive(Debug, Deserialize)]
struct RawModel {
    #[serde(default)]
    parent: Option<String>,
    #[serde(default)]
    loader: Option<String>,
    #[serde(default)]
    children: FxHashMap<String, RawChild>,
    #[serde(default)]
    textures: FxHashMap<String, String>,
    #[serde(default)]
    elements: Vec<RawElement>,
    #[serde(default)]
    display: FxHashMap<String, RawDisplayEntry>,
    /// 1.21.1 item-model `overrides`: the last entry whose predicates all hold
    /// replaces the whole model. Predicate thresholds stay `Value` so one
    /// non-numeric (post-1.21 object form) entry only vetoes its own override
    /// instead of killing the base model.
    #[serde(default)]
    overrides: Vec<RawOverride>,
}

#[derive(Debug, Deserialize)]
struct RawOverride {
    #[serde(default)]
    predicate: FxHashMap<String, serde_json::Value>,
    #[serde(default)]
    model: String,
}

/// Item id (`minecraft:stone`, `stone`) to the model reference its JSON lives
/// at (`minecraft:item/stone`); override targets (`item/bow_pulling_0`,
/// `minecraft:item/x`) pass through as references as well.
fn item_model_ref(id: &str) -> String {
    let (ns, path) = split_ns(id);
    if path.starts_with("item/") || path.starts_with("block/") {
        return format!("{ns}:{path}");
    }
    format!("{ns}:item/{path}")
}

fn apply_builtin_parent_defaults(
    parent_ref: &str,
    display: &mut FxHashMap<String, RawDisplayEntry>,
    generated: &mut bool,
) -> bool {
    let mut insert = |key: &str, rotation: [f64; 3], translation: [f64; 3], scale: [f64; 3]| {
        display.entry(key.to_owned()).or_insert(RawDisplayEntry {
            rotation,
            translation,
            scale,
        });
    };
    match parent_ref {
        "minecraft:item/handheld" => {
            insert(
                "thirdperson_righthand",
                [0.0, -90.0, 55.0],
                [0.0, 4.0, 0.5],
                [0.85, 0.85, 0.85],
            );
            insert(
                "thirdperson_lefthand",
                [0.0, 90.0, -55.0],
                [0.0, 4.0, 0.5],
                [0.85, 0.85, 0.85],
            );
            insert(
                "firstperson_righthand",
                [0.0, -90.0, 25.0],
                [1.13, 3.2, 1.13],
                [0.68, 0.68, 0.68],
            );
            insert(
                "firstperson_lefthand",
                [0.0, 90.0, -25.0],
                [1.13, 3.2, 1.13],
                [0.68, 0.68, 0.68],
            );
            insert("ground", [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5, 0.5]);
            insert("head", [0.0, 180.0, 0.0], [0.0, 13.0, 7.0], [1.0, 1.0, 1.0]);
            insert("fixed", [0.0, 180.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
            *generated = true;
            true
        }
        "minecraft:item/generated" => {
            insert("ground", [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5, 0.5]);
            insert("head", [0.0, 180.0, 0.0], [0.0, 13.0, 7.0], [1.0, 1.0, 1.0]);
            insert(
                "thirdperson_righthand",
                [0.0, 0.0, 0.0],
                [0.0, 3.0, 1.0],
                [0.55, 0.55, 0.55],
            );
            insert(
                "firstperson_righthand",
                [0.0, -90.0, 25.0],
                [1.13, 3.2, 1.13],
                [0.68, 0.68, 0.68],
            );
            insert("fixed", [0.0, 180.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
            *generated = true;
            true
        }
        "minecraft:block/block" | "minecraft:block/cube_all" | "minecraft:block/cube" => {
            insert(
                "gui",
                [30.0, 225.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.625, 0.625, 0.625],
            );
            insert(
                "ground",
                [0.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.25, 0.25, 0.25],
            );
            insert("fixed", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]);
            insert(
                "thirdperson_righthand",
                [75.0, 45.0, 0.0],
                [0.0, 2.5, 0.0],
                [0.375, 0.375, 0.375],
            );
            insert(
                "firstperson_righthand",
                [0.0, 45.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.4, 0.4, 0.4],
            );
            insert(
                "firstperson_lefthand",
                [0.0, 225.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.4, 0.4, 0.4],
            );
            true
        }
        _ => false,
    }
}

/// An override `model` value to a full model reference.
fn normalize_model_ref(model: &str) -> String {
    if model.contains(':') {
        model.to_owned()
    } else {
        format!("minecraft:{model}")
    }
}

/// Predicate keys may be namespaced (`minecraft:trim_type`) or bare
/// (`pulling`); both name the same 1.21.1 item property.
fn predicate_short_name(key: &str) -> &str {
    key.rsplit_once(':').map_or(key, |(_, s)| s)
}

/// Value of one 1.21.1 item-model predicate for a stack: `custom_model_data`
/// reads `floats[0]` (0 without data), `damage` is the damage fraction (any
/// damage reads as fully worn without a `max_damage` component to scale by),
/// `damaged` is 0/1, `count` is the stack size, everything else (time, angle,
/// pulling, cast, ...) has no snapshot source and defaults to 0.
fn predicate_value(name: &str, stack: &FxHashMap<String, NbtValue>, count: i32) -> f64 {
    match name {
        "custom_model_data" => custom_model_data_float(stack).unwrap_or(0.0),
        "damage" => {
            let damage = stack
                .get("components")
                .and_then(NbtValue::as_compound)
                .and_then(|c| c.get("minecraft:damage"))
                .and_then(NbtValue::as_f64)
                .unwrap_or(0.0);
            if damage <= 0.0 {
                return 0.0;
            }
            let max = stack
                .get("components")
                .and_then(NbtValue::as_compound)
                .and_then(|c| c.get("minecraft:max_damage"))
                .and_then(NbtValue::as_f64)
                .unwrap_or(0.0);
            if max > 0.0 {
                (damage / max).clamp(0.0, 1.0)
            } else {
                1.0
            }
        }
        "damaged" => {
            let damage = stack
                .get("components")
                .and_then(NbtValue::as_compound)
                .and_then(|c| c.get("minecraft:damage"))
                .and_then(NbtValue::as_f64)
                .unwrap_or(0.0);
            f64::from(damage > 0.0)
        }
        "count" => f64::from(count),
        _ => 0.0,
    }
}

/// First float of the 1.21 `minecraft:custom_model_data` component (a bare
/// number reads as-is), or the legacy `CustomModelData` int tag.
fn custom_model_data_float(stack: &FxHashMap<String, NbtValue>) -> Option<f64> {
    let components = stack.get("components").and_then(NbtValue::as_compound);
    if let Some(value) = components.and_then(|c| c.get("minecraft:custom_model_data")) {
        if let Some(number) = value.as_f64() {
            return Some(number);
        }
        if let Some(compound) = value.as_compound() {
            let floats = compound.get("floats").and_then(NbtValue::as_list);
            match floats {
                Some(list) => return list.first().and_then(NbtValue::as_f64),
                None => return Some(0.0),
            }
        }
    }
    stack
        .get("tag")
        .and_then(NbtValue::as_compound)
        .and_then(|tag| tag.get("CustomModelData"))
        .and_then(NbtValue::as_f64)
}

fn custom_model_data_present(stack: &FxHashMap<String, NbtValue>) -> bool {
    stack
        .get("components")
        .and_then(NbtValue::as_compound)
        .is_some_and(|c| c.contains_key("minecraft:custom_model_data"))
        || stack
            .get("tag")
            .and_then(NbtValue::as_compound)
            .is_some_and(|tag| tag.contains_key("CustomModelData"))
}

#[derive(Debug, Clone, Deserialize)]
struct RawChild {
    #[serde(default)]
    loader: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    textures: FxHashMap<String, String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct RawDisplayEntry {
    #[serde(default)]
    pub rotation: [f64; 3],
    #[serde(default)]
    pub translation: [f64; 3],
    #[serde(default = "one_scale")]
    pub scale: [f64; 3],
}

fn one_scale() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Debug, Clone, Deserialize)]
struct RawElement {
    from: [f64; 3],
    to: [f64; 3],
    #[serde(default)]
    rotation: Option<RawElemRotation>,
    #[serde(default)]
    shade: Option<bool>,
    #[serde(default)]
    faces: FxHashMap<String, RawElemFace>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawElemRotation {
    origin: [f64; 3],
    axis: String,
    angle: f64,
    #[serde(default)]
    rescale: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct RawElemFace {
    #[serde(default)]
    uv: Option<Vec<f64>>,
    texture: String,
    #[serde(default)]
    rotation: i32,
    #[serde(default)]
    tintindex: Option<i32>,
    #[serde(default)]
    cullface: Option<String>,
}

/// Marks a texture reference that must be reduced to its first square tile.
const FIRST_TILE: &str = "@first_tile";

/// Most random choice points of one block state that are tracked per position.
const MAX_CHOICE_POINTS: usize = 8;

/// Most pre-baked combinations of one block state's choice points; further
/// positions keep the first variant (no real pack needs more).
const MAX_BAKED_COMBOS: usize = 64;

/// Most combinations of one block state's choice points before the state is
/// left at its first variant everywhere (a pathological blockstate).
const MAX_VARIANT_STATES: usize = 4096;

/// Fusion connecting textures are a strip of square tiles; the first one is the
/// unconnected base. Other aspect ratios are left as they are.
fn first_tile_of(tex: TexImage) -> TexImage {
    if tex.w <= tex.h || !tex.w.is_multiple_of(tex.h) {
        return tex;
    }
    let side = tex.h;
    let mut pix = Vec::with_capacity(side * side);
    for row in tex.pix.chunks_exact(tex.w) {
        pix.extend_from_slice(&row[..side]);
    }
    TexImage {
        mips: Default::default(),
        w: side,
        h: side,
        has_transparent: pix.iter().any(|p| p.a < 250),
        has_translucent: pix.iter().any(|p| p.a < 250 && p.a > 12),
        pix,
    }
}

/// Pre-baked models of one block state's weighted-variant combinations: every
/// non-first combination of the choice points, keyed by [`VariantPlan::choose`].
/// The renderer picks the entry for the block position; choice `0` (every first
/// entry) is the block's own model and is not stored here.
#[derive(Debug, Clone, Default)]
pub struct VariantModels {
    pub plan: VariantPlan,
    pub combos: FxHashMap<u64, Arc<BakedModel>>,
}

/// Random choice points of one block state: every blockstate entry given as an
/// array of weighted variants. The client picks the entry from the block
/// position, so equal states at different positions can look different.
#[derive(Debug, Clone, Default)]
pub struct VariantPlan {
    /// `multipart` parts draw from a re-seeded generator, `variants` do not.
    multipart: bool,
    /// Weights of the entries of each choice point, in blockstate order.
    weights: Vec<Vec<u32>>,
}

impl VariantPlan {
    /// Variant index per choice point (one byte each, little-endian) of the block at
    /// `(x, y, z)`, using the client's position seed and weighted pick. `0` means every
    /// choice is the first entry.
    pub fn choose(&self, x: i32, y: i32, z: i32) -> u64 {
        let mut random = JavaRandom::new(block_seed(x, y, z));
        let mut roll = random.next_long();
        if self.multipart {
            roll = JavaRandom::new(roll).next_long();
        }
        let mut packed = 0u64;
        for (point, weights) in self.weights.iter().enumerate() {
            packed |= (weighted_index(weights, roll) as u64) << (8 * point);
        }
        packed
    }
}

/// `Mth.getSeed(x, y, z)`: seed of the random source the client uses to pick the
/// model of a block.
fn block_seed(x: i32, y: i32, z: i32) -> i64 {
    let mut l = i64::from(x.wrapping_mul(3_129_871))
        ^ i64::from(z).wrapping_mul(116_129_781)
        ^ i64::from(y);
    l = l
        .wrapping_mul(l)
        .wrapping_mul(42_317_861)
        .wrapping_add(l.wrapping_mul(11));
    l >> 16
}

/// `WeightedRandom.getWeightedItem(list, abs((int) roll) % total)`.
fn weighted_index(weights: &[u32], roll: i64) -> usize {
    let total: i32 = weights.iter().map(|&w| w as i32).sum::<i32>().max(1);
    let mut left = (roll as i32).wrapping_abs() % total;
    for (index, &weight) in weights.iter().enumerate() {
        left -= weight as i32;
        if left < 0 {
            return index;
        }
    }
    0
}

/// `java.util.Random` as `LegacyRandomSource` wraps it.
struct JavaRandom(i64);

impl JavaRandom {
    const MASK: i64 = (1 << 48) - 1;

    fn new(seed: i64) -> Self {
        Self((seed ^ 0x5_DEEC_E66D) & Self::MASK)
    }

    fn next(&mut self, bits: u32) -> i32 {
        self.0 = self.0.wrapping_mul(0x5_DEEC_E66D).wrapping_add(0xB) & Self::MASK;
        (self.0 >> (48 - bits)) as i32
    }

    fn next_long(&mut self) -> i64 {
        let high = i64::from(self.next(32));
        let low = i64::from(self.next(32));
        (high << 32).wrapping_add(low)
    }
}

/// Entry of a choice group: group entry `choices[point]` when the group is a
/// weighted list (consuming one choice point), else its only entry.
fn take_choice(
    mut group: Vec<RawVariantApply>,
    choices: &[u8],
    point: &mut usize,
) -> RawVariantApply {
    let mut index = 0;
    if group.len() > 1 {
        index = choices.get(*point).copied().unwrap_or(0) as usize;
        *point += 1;
    }
    group.swap_remove(index.min(group.len() - 1))
}

/// All entries of a blockstate `apply`: a single object or an array of weighted objects.
fn decode_applies(val: &serde_json::Value) -> Vec<RawVariantApply> {
    match val {
        serde_json::Value::Array(arr) => arr
            .iter()
            .filter_map(|v| serde_json::from_value(v.clone()).ok())
            .collect(),
        other => serde_json::from_value(other.clone())
            .ok()
            .into_iter()
            .collect(),
    }
}

/// Entries of the variant whose key best matches `props`. A key whose pairs all
/// match wins by pair count; when none does, the key with the most matching
/// pairs net of mismatching ones is used. Ties go to the smallest key, so the
/// choice never depends on map order.
fn pick_variant(
    variants: &FxHashMap<String, serde_json::Value>,
    props: &BTreeMap<String, String>,
) -> Option<Vec<RawVariantApply>> {
    let mut best: Option<((bool, isize), &String, &serde_json::Value)> = None;
    for (key, value) in variants {
        let (mut matched, mut mismatched) = (0isize, 0isize);
        for part in key.split(',').filter(|part| !part.is_empty()) {
            match part.split_once('=') {
                Some((name, want)) if props.get(name).map(String::as_str) == Some(want) => {
                    matched += 1;
                }
                _ => mismatched += 1,
            }
        }
        let rank = (mismatched == 0, matched - mismatched);
        let better = best
            .as_ref()
            .is_none_or(|(top, top_key, _)| rank > *top || (rank == *top && key < *top_key));
        if better {
            best = Some((rank, key, value));
        }
    }
    best.map(|(_, _, value)| decode_applies(value))
}

/// Multipart `when`: `OR`/`AND` lists, or property conditions that must all hold. A
/// value is `a|b` for any of, or `!a|b` for none of.
fn match_when(when: Option<&serde_json::Value>, props: &BTreeMap<String, String>) -> bool {
    let Some(val) = when else {
        return true;
    };
    let Some(obj) = val.as_object() else {
        return true;
    };
    if let Some(or_list) = obj.get("OR").and_then(serde_json::Value::as_array) {
        return or_list.iter().any(|sub| match_when(Some(sub), props));
    }
    if let Some(and_list) = obj.get("AND").and_then(serde_json::Value::as_array) {
        return and_list.iter().all(|sub| match_when(Some(sub), props));
    }
    for (k, v) in obj {
        if k == "OR" || k == "AND" {
            continue;
        }
        let want = match v {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Bool(b) => b.to_string(),
            serde_json::Value::Number(n) => n.to_string(),
            _ => continue,
        };
        let (negated, alternatives) = match want.strip_prefix('!') {
            Some(rest) => (true, rest),
            None => (false, want.as_str()),
        };
        let got = props.get(k).map(String::as_str).unwrap_or("");
        if alternatives.split('|').any(|alt| alt == got) == negated {
            return false;
        }
    }
    true
}

fn parse_variant_key_props(key: &str) -> BTreeMap<String, String> {
    let mut props = BTreeMap::new();
    for pair in key.split(',') {
        let pair = pair.trim();
        if let Some((k, v)) = pair.split_once('=') {
            let k = k.trim();
            let v = v.trim();
            if !k.is_empty() {
                props.insert(k.to_owned(), v.to_owned());
            }
        }
    }
    props
}

fn collect_when_props(val: &serde_json::Value, domain: &mut BTreeMap<String, BTreeSet<String>>) {
    let Some(obj) = val.as_object() else {
        return;
    };
    for key in ["OR", "AND"] {
        if let Some(list) = obj.get(key).and_then(serde_json::Value::as_array) {
            for sub in list {
                collect_when_props(sub, domain);
            }
        }
    }
    for (k, v) in obj {
        if k == "OR" || k == "AND" {
            continue;
        }
        let raw = match v {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Bool(b) => b.to_string(),
            serde_json::Value::Number(n) => n.to_string(),
            _ => continue,
        };
        let stripped = raw.strip_prefix('!').unwrap_or(&raw);
        let entry = domain.entry(k.clone()).or_default();
        for alt in stripped.split('|') {
            if !alt.is_empty() {
                entry.insert(alt.to_owned());
            }
        }
    }
}

fn enumerate_prop_combos(
    props: &[(String, Vec<String>)],
    idx: usize,
    max: usize,
    current: &mut BTreeMap<String, String>,
    out: &mut Vec<BTreeMap<String, String>>,
) {
    if out.len() >= max {
        return;
    }
    if idx == props.len() {
        out.push(current.clone());
        return;
    }
    let (name, values) = &props[idx];
    for val in values {
        current.insert(name.clone(), val.clone());
        enumerate_prop_combos(props, idx + 1, max, current, out);
        if out.len() >= max {
            break;
        }
    }
    current.remove(name);
}

fn resolve_tex_ref<'a>(mut reference: &'a str, textures: &'a FxHashMap<String, String>) -> String {
    for _ in 0..16 {
        if let Some(key) = reference.strip_prefix('#') {
            let Some(next) = textures.get(key) else {
                return String::new();
            };
            reference = next.as_str();
        } else {
            return reference.to_owned();
        }
    }
    String::new()
}

fn is_custom_mesh_loader(loader: Option<&str>) -> bool {
    loader.is_some_and(|l| l.ends_with(":obj"))
}

fn is_fusion_loader(loader: Option<&str>) -> bool {
    loader == Some("fusion:model")
}

fn is_composite_loader(loader: Option<&str>) -> bool {
    loader.is_some_and(|l| l.ends_with(":composite"))
}

impl BakedModel {
    /// Block-local bounds of geometry sticking out of the 0..1 cube, if any.
    /// The raymarcher tests each voxel's own model only, so protruding parts
    /// must additionally be indexed in the voxels they reach into.
    pub fn overhang(&self) -> Option<Aabb> {
        if self.invisible {
            return None;
        }
        let mut acc: Option<Aabb> = None;
        let mut grow = |b: Aabb| {
            acc = Some(acc.map_or(b, |a| a.union(b)));
        };
        for e in &self.elements {
            let b = e.bounds;
            if b.min_x < 0.0
                || b.min_y < 0.0
                || b.min_z < 0.0
                || b.max_x > 1.0
                || b.max_y > 1.0
                || b.max_z > 1.0
            {
                grow(b);
            }
        }
        for t in &self.tris {
            let b = Aabb::new(
                t.v0[0].min(t.v1[0]).min(t.v2[0]),
                t.v0[1].min(t.v1[1]).min(t.v2[1]),
                t.v0[2].min(t.v1[2]).min(t.v2[2]),
                t.v0[0].max(t.v1[0]).max(t.v2[0]),
                t.v0[1].max(t.v1[1]).max(t.v2[1]),
                t.v0[2].max(t.v1[2]).max(t.v2[2]),
            );
            if b.min_x < 0.0
                || b.min_y < 0.0
                || b.min_z < 0.0
                || b.max_x > 1.0
                || b.max_y > 1.0
                || b.max_z > 1.0
            {
                grow(b);
            }
        }
        acc
    }
}

/// One Wavefront OBJ face: (vertex, uv) corners with a flat normal.
struct ObjFace {
    material: String,
    normal: [f64; 3],
    idx: Vec<(usize, usize)>,
}

impl ObjFace {
    /// Fan-triangulate into (corner, corner, corner) triples.
    fn tris(&self) -> Vec<[(usize, usize); 3]> {
        let mut out = Vec::new();
        for k in 1..self.idx.len().saturating_sub(1) {
            out.push([self.idx[0], self.idx[k], self.idx[k + 1]]);
        }
        out
    }
}

/// Minimal Wavefront OBJ mesh in block units: positions, texture UVs and flat
/// faces. Only what static block models need (v/vt/vn/f/usemtl); groups,
/// smoothing and material libraries are ignored.
struct ObjMesh {
    verts: Vec<[f64; 3]>,
    uvs: Vec<[f32; 2]>,
    faces: Vec<ObjFace>,
}

impl ObjMesh {
    fn apply(&mut self, m: &Affine3x4) {
        for v in &mut self.verts {
            (v[0], v[1], v[2]) = m.apply_point(v[0], v[1], v[2]);
        }
        for f in &mut self.faces {
            let (mut nx, mut ny, mut nz) = m.apply_dir(f.normal[0], f.normal[1], f.normal[2]);
            let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
            (nx, ny, nz) = (nx / len, ny / len, nz / len);
            f.normal = [nx, ny, nz];
        }
    }
}

fn parse_obj_mesh(raw: &[u8]) -> Option<ObjMesh> {
    let text = std::str::from_utf8(raw).ok()?;
    let mut verts = Vec::new();
    let mut uvs = Vec::new();
    let mut normals = Vec::new();
    let mut faces = Vec::new();
    let mut material = String::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (head, tail) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let tail = tail.trim();
        match head {
            "v" => {
                let mut p = [0.0; 3];
                for (i, s) in tail.split_whitespace().take(3).enumerate() {
                    p[i] = s.parse().ok()?;
                }
                verts.push(p);
            }
            "vt" => {
                let mut uv = [0.0; 2];
                for (i, s) in tail.split_whitespace().take(2).enumerate() {
                    uv[i] = s.parse::<f32>().ok()?;
                }
                // OBJ V grows upwards, PNG rows downwards.
                uvs.push([uv[0], 1.0 - uv[1]]);
            }
            "vn" => {
                let mut n = [0.0; 3];
                for (i, s) in tail.split_whitespace().take(3).enumerate() {
                    n[i] = s.parse().ok()?;
                }
                normals.push(n);
            }
            "usemtl" => material = tail.to_owned(),
            "f" => {
                let mut idx = Vec::new();
                let mut vn = None;
                for corner in tail.split_whitespace() {
                    let mut parts = corner.split('/');
                    let vi: isize = parts.next()?.parse().ok()?;
                    let vti: isize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    let vni: Option<isize> = parts.next().and_then(|s| s.parse().ok());
                    if let Some(n) = vni {
                        vn.get_or_insert(n);
                    }
                    let vi = if vi < 0 {
                        verts.len().checked_sub((-vi) as usize)?
                    } else {
                        (vi as usize).checked_sub(1)?
                    };
                    let vti = if vti < 0 {
                        uvs.len().checked_sub((-vti) as usize)?
                    } else if vti > 0 {
                        (vti as usize).checked_sub(1)?
                    } else {
                        continue;
                    };
                    if vi >= verts.len() || vti >= uvs.len() {
                        return None;
                    }
                    idx.push((vi, vti));
                }
                if idx.len() < 3 {
                    continue;
                }
                let normal = vn
                    .and_then(|n| {
                        let n = if n < 0 {
                            normals.len().checked_sub((-n) as usize)?
                        } else {
                            (n as usize).checked_sub(1)?
                        };
                        normals.get(n).copied()
                    })
                    .unwrap_or_else(|| flat_normal(&verts, &idx));
                faces.push(ObjFace {
                    material: material.clone(),
                    normal,
                    idx,
                });
            }
            _ => {}
        }
    }
    if verts.is_empty() || faces.is_empty() {
        return None;
    }
    Some(ObjMesh { verts, uvs, faces })
}

fn flat_normal(verts: &[[f64; 3]], idx: &[(usize, usize)]) -> [f64; 3] {
    let (a, b, c) = (verts[idx[0].0], verts[idx[1].0], verts[idx[2].0]);
    let (ux, uy, uz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    let (vx, vy, vz) = (c[0] - a[0], c[1] - a[1], c[2] - a[2]);
    let mut n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len > 1e-9 {
        n = [n[0] / len, n[1] / len, n[2] / len];
    }
    n
}

pub fn split_ns(id: &str) -> (&str, &str) {
    match id.split_once(':') {
        Some((ns, path)) => (ns, path),
        None => ("minecraft", id),
    }
}

pub fn short_block_name(name: &str) -> &str {
    name.rsplit_once(':').map_or(name, |(_, s)| s)
}

fn face_index(name: &str) -> Option<usize> {
    match name {
        "down" => Some(FACE_DOWN),
        "up" => Some(FACE_UP),
        "north" => Some(FACE_NORTH),
        "south" => Some(FACE_SOUTH),
        "west" => Some(FACE_WEST),
        "east" => Some(FACE_EAST),
        _ => None,
    }
}

fn compute_face_uv(
    fi: usize,
    from: [f64; 3],
    to: [f64; 3],
    uv: Option<&[f64]>,
) -> (f32, f32, f32, f32) {
    if let Some(u) = uv
        && u.len() == 4
    {
        return (
            (u[0] / 16.0) as f32,
            (u[1] / 16.0) as f32,
            (u[2] / 16.0) as f32,
            (u[3] / 16.0) as f32,
        );
    }
    let (u0, v0, u1, v1) = match fi {
        FACE_DOWN => (from[0], 16.0 - to[2], to[0], 16.0 - from[2]),
        FACE_UP => (from[0], from[2], to[0], to[2]),
        FACE_NORTH => (16.0 - to[0], 16.0 - to[1], 16.0 - from[0], 16.0 - from[1]),
        FACE_SOUTH => (from[0], 16.0 - to[1], to[0], 16.0 - from[1]),
        FACE_WEST => (from[2], 16.0 - to[1], to[2], 16.0 - from[1]),
        FACE_EAST => (16.0 - to[2], 16.0 - to[1], 16.0 - from[2], 16.0 - from[1]),
        _ => (0.0, 0.0, 16.0, 16.0),
    };
    (
        (u0 / 16.0) as f32,
        (v0 / 16.0) as f32,
        (u1 / 16.0) as f32,
        (v1 / 16.0) as f32,
    )
}

/// Blockstate facing permutation of a baked face set, shared by the
/// rotation-free path and the element-rotation path so `uvlock` behaves the
/// same for both. The box is threaded through only because the rotation
/// helpers transform it alongside the faces; only the faces are kept.
fn permute_faces(mut faces: [BakedFace; 6], bs_x: i32, bs_y: i32, uvlock: bool) -> [BakedFace; 6] {
    let mut b = Aabb::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0);
    if bs_x != 0 {
        (b, faces) = rotate_axis_x90(b, faces, bs_x / 90, uvlock);
    }
    if bs_y != 0 {
        (b, faces) = rotate_axis_y90(b, faces, bs_y / 90, uvlock);
    }
    let _ = b;
    faces
}

/// Direction after one blockstate `x` quarter turn, the same permutation as the faces.
fn rotate_dir_x90(dir: usize) -> usize {
    match dir {
        FACE_UP => FACE_NORTH,
        FACE_NORTH => FACE_DOWN,
        FACE_DOWN => FACE_SOUTH,
        FACE_SOUTH => FACE_UP,
        other => other,
    }
}

/// Direction after one blockstate `y` quarter turn, the same permutation as the faces.
fn rotate_dir_y90(dir: usize) -> usize {
    match dir {
        FACE_NORTH => FACE_EAST,
        FACE_EAST => FACE_SOUTH,
        FACE_SOUTH => FACE_WEST,
        FACE_WEST => FACE_NORTH,
        other => other,
    }
}

fn rotate_axis_x90(
    mut b: Aabb,
    mut f: [BakedFace; 6],
    steps: i32,
    uvlock: bool,
) -> (Aabb, [BakedFace; 6]) {
    for _ in 0..steps.rem_euclid(4) {
        b = Aabb::new(
            b.min_x,
            b.min_z,
            1.0 - b.max_y,
            b.max_x,
            b.max_z,
            1.0 - b.min_y,
        );
        let mut nf: [BakedFace; 6] = Default::default();
        nf[FACE_NORTH] = f[FACE_UP].clone();
        nf[FACE_DOWN] = f[FACE_NORTH].clone();
        nf[FACE_SOUTH] = f[FACE_DOWN].clone();
        nf[FACE_UP] = f[FACE_SOUTH].clone();
        nf[FACE_WEST] = f[FACE_WEST].clone();
        nf[FACE_EAST] = f[FACE_EAST].clone();
        for face in &mut nf {
            face.cullface = face.cullface.map(|d| rotate_dir_x90(d as usize) as u8);
        }
        if !uvlock {
            nf[FACE_WEST].uv_rot = (nf[FACE_WEST].uv_rot + 270) % 360;
            nf[FACE_EAST].uv_rot = (nf[FACE_EAST].uv_rot + 90) % 360;
            nf[FACE_NORTH].uv_rot = (nf[FACE_NORTH].uv_rot + 180) % 360;
            nf[FACE_DOWN].uv_rot = (nf[FACE_DOWN].uv_rot + 180) % 360;
        }
        f = nf;
    }
    (b, f)
}

fn rotate_axis_y90(
    mut b: Aabb,
    mut f: [BakedFace; 6],
    steps: i32,
    uvlock: bool,
) -> (Aabb, [BakedFace; 6]) {
    for _ in 0..steps.rem_euclid(4) {
        b = Aabb::new(
            1.0 - b.max_z,
            b.min_y,
            b.min_x,
            1.0 - b.min_z,
            b.max_y,
            b.max_x,
        );
        let mut nf: [BakedFace; 6] = Default::default();
        nf[FACE_EAST] = f[FACE_NORTH].clone();
        nf[FACE_SOUTH] = f[FACE_EAST].clone();
        nf[FACE_WEST] = f[FACE_SOUTH].clone();
        nf[FACE_NORTH] = f[FACE_WEST].clone();
        nf[FACE_UP] = f[FACE_UP].clone();
        nf[FACE_DOWN] = f[FACE_DOWN].clone();
        for face in &mut nf {
            face.cullface = face.cullface.map(|d| rotate_dir_y90(d as usize) as u8);
        }
        if !uvlock {
            nf[FACE_UP].uv_rot = (nf[FACE_UP].uv_rot + 90) % 360;
            nf[FACE_DOWN].uv_rot = (nf[FACE_DOWN].uv_rot + 270) % 360;
        }
        f = nf;
    }
    (b, f)
}

fn blockstate_x_mat(deg: i32) -> Affine3x4 {
    let steps = deg.rem_euclid(360) / 90;
    let mut m = Affine3x4::IDENTITY;
    // (x', y', z') = (x, z, 1 - y)
    let step = Affine3x4([
        1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, -1.0, 0.0, 1.0,
    ]);
    for _ in 0..steps {
        m = step.mul(&m);
    }
    m
}

fn blockstate_y_mat(deg: i32) -> Affine3x4 {
    let steps = deg.rem_euclid(360) / 90;
    let mut m = Affine3x4::IDENTITY;
    // (x', y', z') = (1 - z, y, x)
    let step = Affine3x4([
        0.0, 0.0, -1.0, 1.0, //
        0.0, 1.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, 0.0,
    ]);
    for _ in 0..steps {
        m = step.mul(&m);
    }
    m
}

fn elem_rotation_mat(rot: &RawElemRotation) -> Affine3x4 {
    let (px, py, pz) = (
        rot.origin[0] / 16.0,
        rot.origin[1] / 16.0,
        rot.origin[2] / 16.0,
    );
    let rad = rot.angle.to_radians();
    let (co, si) = (rad.cos(), rad.sin());
    let scale = if rot.rescale && co.abs() > 1e-4 {
        1.0 / co.abs()
    } else {
        1.0
    };
    let (r, s) = match rot.axis.as_str() {
        "x" => (
            Affine3x4([
                1.0, 0.0, 0.0, 0.0, //
                0.0, co, -si, 0.0, //
                0.0, si, co, 0.0,
            ]),
            Affine3x4::scale(1.0, scale, scale),
        ),
        "y" => (
            Affine3x4([
                co, 0.0, si, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                -si, 0.0, co, 0.0,
            ]),
            Affine3x4::scale(scale, 1.0, scale),
        ),
        "z" => (
            Affine3x4([
                co, -si, 0.0, 0.0, //
                si, co, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0,
            ]),
            Affine3x4::scale(scale, scale, 1.0),
        ),
        _ => (Affine3x4::IDENTITY, Affine3x4::IDENTITY),
    };
    Affine3x4::translation(px, py, pz)
        .mul(&s)
        .mul(&r)
        .mul(&Affine3x4::translation(-px, -py, -pz))
}

/// Vanilla `GrassColor`/`FoliageColor` lookup: `x` follows temperature, `y`
/// downfall scaled by temperature, into the 256x256 colormap (scaled to any size).
pub fn colormap_color(map: &TexImage, temperature: f32, downfall: f32) -> [f32; 3] {
    let t = temperature.clamp(0.0, 1.0);
    let h = (downfall.clamp(0.0, 1.0) * t).clamp(0.0, 1.0);
    let w = map.w.max(1);
    let hgt = map.h.max(1);
    let x = ((1.0 - t) * (w as f32 - 1.0)) as usize;
    let y = ((1.0 - h) * (hgt as f32 - 1.0)) as usize;
    map.pix
        .get(y.min(hgt - 1) * w + x.min(w - 1))
        .map(|p| {
            [
                f32::from(p.r) / 255.0,
                f32::from(p.g) / 255.0,
                f32::from(p.b) / 255.0,
            ]
        })
        .unwrap_or([1.0, 1.0, 1.0])
}

/// Frame of an animated texture strip to sample: (frame_w, frame_h, frame_index).
/// Vanilla stacks frames vertically; a frame is a width-sized square unless the
/// `.mcmeta` animation sets `width`/`height`. Only the still frame matters here:
/// frame 0, or the first listed entry of `frames` (a bare index or `{"index":N}`);
/// `frametime` only sets animation speed and is ignored.
fn animation_frame(mcmeta: Option<&[u8]>, img_w: usize, _img_h: usize) -> (usize, usize, usize) {
    let fallback = (img_w.max(1), img_w.max(1), 0);
    let Some(raw) = mcmeta else {
        return fallback;
    };
    let meta: serde_json::Value = serde_json::from_slice(raw).unwrap_or_default();
    let anim = meta.get("animation");
    let dim = |key: &str, default: usize| {
        anim.and_then(|a| a.get(key))
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .unwrap_or(default)
    };
    let fw = dim("width", img_w.max(1));
    let fh = dim("height", fw);
    let index = anim
        .and_then(|a| a.get("frames"))
        .and_then(serde_json::Value::as_array)
        .and_then(|frames| frames.first())
        .and_then(|entry| {
            entry
                .as_u64()
                .or_else(|| entry.get("index").and_then(serde_json::Value::as_u64))
        })
        .unwrap_or(0) as usize;
    (fw, fh, index)
}

/// Crops an animated strip to its still frame. Without `.mcmeta` metadata this is
/// the legacy top square of a vertical strip; with metadata the frame the mcmeta
/// sizes (frame 0, or the first listed frame). Anything that does not fit falls
/// back to the legacy crop so a corrupt mcmeta can never blank a texture.
fn select_animation_frame(tex: TexImage, mcmeta: Option<&[u8]>, legacy_crop: bool) -> TexImage {
    let (fw, fh, fi) = animation_frame(mcmeta, tex.w, tex.h);
    if fw > 0 && fh > 0 && fw <= tex.w && fi.saturating_mul(fh).saturating_add(fh) <= tex.h {
        let top = fi * fh;
        let mut pix = Vec::with_capacity(fw * fh);
        for row in tex.pix.chunks_exact(tex.w).skip(top).take(fh) {
            pix.extend_from_slice(&row[..fw]);
        }
        if pix.len() == fw * fh {
            return TexImage {
                mips: Default::default(),
                w: fw,
                h: fh,
                has_transparent: pix.iter().any(|p| p.a < 250),
                has_translucent: pix.iter().any(|p| p.a < 250 && p.a > 12),
                pix,
            };
        }
    }
    if mcmeta.is_none() && legacy_crop && tex.h > tex.w && tex.h.is_multiple_of(tex.w) {
        let mut cropped = tex;
        cropped.h = cropped.w;
        cropped.pix.truncate(cropped.w * cropped.h);
        return cropped;
    }
    tex
}

pub fn decode_png(raw: &[u8]) -> Option<TexImage> {
    decode_png_raw(raw, false)
}

pub(crate) fn decode_png_raw(raw: &[u8], crop_animated_strip: bool) -> Option<TexImage> {
    let mut dec = png::Decoder::new(Cursor::new(raw));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let w = info.width as usize;
    let mut h = info.height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    if crop_animated_strip && h > w && h.is_multiple_of(w) {
        h = w;
    }
    let bytes = &buf[..info.buffer_size()];
    let mut pix = Vec::with_capacity(w * h);
    let mut has_transparent = false;
    let mut has_translucent = false;

    match info.color_type {
        png::ColorType::Rgba => {
            for &[r, g, b, a] in bytes.as_chunks::<4>().0.iter().take(w * h) {
                if a < 250 {
                    has_transparent = true;
                    if a > 12 {
                        has_translucent = true;
                    }
                }
                pix.push(Texel { r, g, b, a });
            }
        }
        png::ColorType::Rgb => {
            for &[r, g, b] in bytes.as_chunks::<3>().0.iter().take(w * h) {
                pix.push(Texel { r, g, b, a: 255 });
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for &[g, a] in bytes.as_chunks::<2>().0.iter().take(w * h) {
                if a < 250 {
                    has_transparent = true;
                    if a > 12 {
                        has_translucent = true;
                    }
                }
                pix.push(Texel { r: g, g, b: g, a });
            }
        }
        png::ColorType::Grayscale => {
            for &g in bytes.iter().take(w * h) {
                pix.push(Texel {
                    r: g,
                    g,
                    b: g,
                    a: 255,
                });
            }
        }
        png::ColorType::Indexed => return None,
    }
    if pix.len() < w * h {
        return None;
    }
    Some(TexImage {
        mips: Default::default(),
        w,
        h,
        pix,
        has_transparent,
        has_translucent,
    })
}

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-3
}

/// The 16 dye colours of vanilla beds; other `*_bed` blocks (e.g. Blockfield's invisible
/// `track_bed` collision block) are not beds.
const DYE_COLORS: [&str; 16] = [
    "white",
    "orange",
    "magenta",
    "light_blue",
    "yellow",
    "lime",
    "pink",
    "gray",
    "light_gray",
    "cyan",
    "purple",
    "blue",
    "brown",
    "green",
    "red",
    "black",
];

pub fn is_air_or_invisible(short: &str) -> bool {
    matches!(
        short,
        "" | "air"
            | "cave_air"
            | "void_air"
            | "barrier"
            | "light"
            | "structure_void"
            | "moving_piston"
    )
}

pub fn is_leaves_name(short: &str) -> bool {
    short.contains("leaves")
}

fn is_translucent_name(short: &str) -> bool {
    short == "water"
        || short == "ice"
        || short == "frosted_ice"
        || short == "slime_block"
        || short == "honey_block"
        || short.contains("stained_glass")
        || short == "tinted_glass"
        || short == "nether_portal"
}

/// Block light emitted by a block state, as the vanilla `lightLevel` of the block.
/// Unknown (modded) names containing `lamp`, `lantern`, `neon` or `glow` emit 15/14
/// unless a `lit`/`powered` property says they are off.
pub fn block_light_level(short: &str, props: &BTreeMap<String, String>) -> u8 {
    let prop = |key: &str| props.get(key).map(String::as_str);
    let lit = prop("lit") != Some("false");
    let count = |key: &str| prop(key).and_then(|v| v.parse::<u8>().ok());
    let lit_only = |level: u8| {
        if prop("lit") == Some("true") {
            level
        } else {
            0
        }
    };
    match short {
        "torch" | "wall_torch" | "end_rod" => 14,
        "soul_torch" | "soul_wall_torch" | "soul_lantern" | "soul_fire" | "crying_obsidian" => 10,
        "lantern"
        | "glowstone"
        | "sea_lantern"
        | "shroomlight"
        | "ochre_froglight"
        | "verdant_froglight"
        | "pearlescent_froglight"
        | "jack_o_lantern"
        | "beacon"
        | "conduit"
        | "lava"
        | "fire"
        | "end_gateway"
        | "end_portal"
        | "lava_cauldron" => 15,
        "redstone_torch" | "redstone_wall_torch" => lit_only(7),
        "redstone_lamp" => lit_only(15),
        "campfire" => lit_only(15),
        "soul_campfire" => lit_only(10),
        "furnace" | "blast_furnace" | "smoker" => lit_only(13),
        "redstone_ore" | "deepslate_redstone_ore" => lit_only(9),
        "copper_bulb" => lit_only(15),
        "exposed_copper_bulb" => lit_only(12),
        "weathered_copper_bulb" => lit_only(8),
        "oxidized_copper_bulb" => lit_only(4),
        "candle_cake" => lit_only(3),
        "candle" => lit_only(3 * count("candles").unwrap_or(1).clamp(1, 4)),
        s if s.ends_with("_candle") => lit_only(3 * count("candles").unwrap_or(1).clamp(1, 4)),
        "sea_pickle" if prop("waterlogged") == Some("true") => {
            3 + 3 * count("pickles").unwrap_or(1).clamp(1, 4)
        }
        "sea_pickle" => 0,
        "respawn_anchor" => match count("charges").unwrap_or(0) {
            0 => 0,
            n => (4 * n.min(4)).saturating_sub(1).min(15),
        },
        "magma_block" => 3,
        "amethyst_cluster" => 5,
        "large_amethyst_bud" => 4,
        "medium_amethyst_bud" => 2,
        "small_amethyst_bud" => 1,
        "glow_lichen" => 7,
        "cave_vines" | "cave_vines_plant" if prop("berries") == Some("true") => 14,
        "enchanting_table" | "ender_chest" => 7,
        "nether_portal" => 11,
        "sculk_catalyst" => 6,
        "sculk_sensor"
        | "calibrated_sculk_sensor"
        | "brewing_stand"
        | "dragon_egg"
        | "end_portal_frame" => 1,
        s if s.contains("lamp") || s.contains("light_bulb") || s.contains("fluorescent") => {
            if lit && prop("powered") != Some("false") {
                15
            } else {
                0
            }
        }
        s if (s.contains("lantern") || s.contains("neon") || s.contains("glow")) && lit => 14,
        _ => 0,
    }
}

/// Blocks the client draws at full brightness regardless of light (`emissiveRendering`
/// and fluids that carry their own glow). Other emitters light their surroundings and
/// are shaded through the lightmap like any block.
pub fn is_fullbright_material(short: &str) -> bool {
    matches!(
        short,
        "lava" | "magma_block" | "fire" | "soul_fire" | "end_portal" | "end_gateway"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn props(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn plan(multipart: bool, weights: &[u32]) -> VariantPlan {
        VariantPlan {
            multipart,
            weights: vec![weights.to_vec()],
        }
    }

    #[test]
    fn java_random_matches_the_jdk() {
        assert_eq!(JavaRandom::new(0).next_long(), -4_962_768_465_676_381_896);
    }

    #[test]
    fn weighted_choice_matches_the_client_at_known_positions() {
        // Values produced by `Mth.getSeed` + `Random.nextLong` + `WeightedRandom` on a JDK.
        let cases: [((i32, i32, i32), u64, u64); 8] = [
            ((0, 0, 0), 0, 1),
            ((1, 0, 0), 1, 1),
            ((0, 0, 1), 1, 0),
            ((5, 64, -3), 1, 1),
            ((-7, 70, 12), 0, 1),
            ((100, 10, -250), 1, 0),
            ((-455, 84, -248), 0, 1),
            ((3, 3, 3), 1, 0),
        ];
        let variants = plan(false, &[1, 1]);
        let parts = plan(true, &[1, 1]);
        for ((x, y, z), by_variants, by_parts) in cases {
            assert_eq!(
                variants.choose(x, y, z),
                by_variants,
                "variants at {x},{y},{z}"
            );
            assert_eq!(parts.choose(x, y, z), by_parts, "multipart at {x},{y},{z}");
        }
    }

    #[test]
    fn weights_skew_the_choice() {
        let plan = plan(false, &[1, 3]);
        let mut first = 0;
        for x in 0..64 {
            for z in 0..64 {
                first += usize::from(plan.choose(x, 64, z) == 0);
            }
        }
        assert!(
            (700..1350).contains(&first),
            "weight 1 of 4 must win about a quarter of 4096 positions, got {first}"
        );
    }

    #[test]
    fn variant_without_exact_match_uses_the_closest_key() {
        let variants: FxHashMap<String, serde_json::Value> = serde_json::from_str(
            r#"{"facing=east,lit=true":{"model":"m:east"},"facing=north,lit=false":{"model":"m:north"}}"#,
        )
        .unwrap();
        let picked = pick_variant(&variants, &props(&[("facing", "north")])).unwrap();
        assert_eq!(picked[0].model, "m:north");
    }

    #[test]
    fn variant_arrays_keep_every_entry_and_weight() {
        let variants: FxHashMap<String, serde_json::Value> =
            serde_json::from_str(r#"{"":[{"model":"m:a","weight":2},{"model":"m:b"}]}"#).unwrap();
        let picked = pick_variant(&variants, &props(&[])).unwrap();
        let seen: Vec<_> = picked
            .iter()
            .map(|a| (a.model.as_str(), a.weight))
            .collect();
        assert_eq!(seen, [("m:a", 2), ("m:b", 1)]);
    }

    #[test]
    fn when_values_can_be_negated() {
        let when = |json: &str| serde_json::from_str::<serde_json::Value>(json).unwrap();
        let state = props(&[("north", "low"), ("south", "none")]);
        assert!(match_when(Some(&when(r#"{"north":"!none"}"#)), &state));
        assert!(!match_when(Some(&when(r#"{"south":"!none"}"#)), &state));
        assert!(!match_when(Some(&when(r#"{"north":"!low|tall"}"#)), &state));
        assert!(match_when(Some(&when(r#"{"north":"low|tall"}"#)), &state));
        assert!(match_when(
            Some(&when(r#"{"OR":[{"south":"!none"},{"north":"!none"}]}"#)),
            &state
        ));
    }

    #[test]
    fn first_tile_keeps_only_the_leading_square() {
        let texel = |r| Texel {
            r,
            g: 0,
            b: 0,
            a: 255,
        };
        let strip = TexImage {
            mips: Default::default(),
            w: 4,
            h: 2,
            pix: [1, 2, 3, 4, 5, 6, 7, 8].map(texel).to_vec(),
            has_transparent: false,
            has_translucent: false,
        };
        let tile = first_tile_of(strip);
        assert_eq!((tile.w, tile.h), (2, 2));
        let reds: Vec<u8> = tile.pix.iter().map(|p| p.r).collect();
        assert_eq!(reds, [1, 2, 5, 6]);
    }

    #[test]
    fn cullface_turns_with_the_variant_rotation() {
        assert_eq!(rotate_dir_y90(FACE_NORTH), FACE_EAST);
        assert_eq!(rotate_dir_x90(FACE_UP), FACE_NORTH);
        assert_eq!(rotate_dir_y90(FACE_UP), FACE_UP);
        let mut faces: [BakedFace; 6] = Default::default();
        faces[FACE_NORTH].present = true;
        faces[FACE_NORTH].cullface = Some(FACE_NORTH as u8);
        let (_, turned) = rotate_axis_y90(Aabb::UNIT, faces, 1, false);
        assert_eq!(turned[FACE_EAST].cullface, Some(FACE_EAST as u8));
        assert!(turned[FACE_NORTH].cullface.is_none());
    }
}
