//! The world that clips stand in, read and cut into triangles once for all of them.
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::assets::{AssetPack, CloudPattern};
use crate::mesh::{Mesh, Textures};
use crate::renderer::{Camera, raster};
use crate::shot::Shot;
use crate::world::{WorldScene, load_world};

/// A block with the number of its kind, as the world hands it out.
type Taken = ([i32; 3], u16);

/// Worlds come here once; the clips that follow in the same one take it ready.
pub struct Ground {
    pack: Option<AssetPack>,
    land: Option<Land>,
}

/// One world without the blocks that its clips break.
struct Land {
    path: PathBuf,
    world: WorldScene,
    images: Textures,
    /// Triangles of chunks, each from its own corner.
    chunks: FxHashMap<(i32, i32), Mesh>,
    broken: Vec<Vec<[i32; 3]>>,
    taken: Vec<Vec<Taken>>,
    /// The broken blocks of each blast, as triangles of the chunks they stand in.
    standing: Vec<Vec<((i32, i32), Mesh)>>,
}

/// What a clip sees of the world.
pub(crate) struct Around {
    pub terrain: Mesh,
    /// Blocks that stand until the moment they break at.
    pub standing: Vec<(usize, Mesh)>,
    pub images: Textures,
}

impl Ground {
    pub fn new(assets: Option<&Path>) -> Result<Self, String> {
        let pack = assets.map(AssetPack::open).transpose()?;
        Ok(Self { pack, land: None })
    }

    /// Reads a world before the first clip asks for it.
    pub fn visit(&mut self, world: &Path) -> Result<(), String> {
        if self.land.as_ref().is_none_or(|land| land.path != world) {
            self.land = Some(Land {
                path: world.to_owned(),
                world: load_world(world, self.pack.as_ref())?,
                images: Textures::default(),
                chunks: FxHashMap::default(),
                broken: Vec::new(),
                taken: Vec::new(),
                standing: Vec::new(),
            });
        }
        Ok(())
    }

    /// The assets that the worlds are drawn with.
    pub fn pack(&self) -> Option<&AssetPack> {
        self.pack.as_ref()
    }

    pub(crate) fn clouds(&self) -> Option<&CloudPattern> {
        self.pack.as_ref()?.clouds.as_ref()
    }

    /// The world around `eye`, moved so that `origin` is at zero.
    pub(crate) fn around(
        &mut self,
        shot: &Shot,
        eye: Camera,
        origin: [f64; 3],
    ) -> Result<Around, String> {
        self.visit(&shot.world)?;
        let land = self.land.as_mut().ok_or("no world")?;
        let broken = shot.broken.iter().map(|broken| broken.blocks.clone());
        land.breaks(broken.collect());
        Ok(land.around(shot, eye, origin))
    }
}

impl Land {
    /// Takes away the blocks that a clip breaks, unless the last one broke the same.
    fn breaks(&mut self, broken: Vec<Vec<[i32; 3]>>) {
        if self.broken == broken {
            return;
        }
        for blocks in std::mem::take(&mut self.taken) {
            self.world.put_blocks(&blocks);
        }
        self.chunks.clear();
        for blocks in &broken {
            self.taken.push(self.world.take_blocks(blocks));
        }
        let images = &mut self.images;
        let world = &mut self.world;
        let alone = self.taken.iter().map(|blocks| {
            world.alone(blocks, |world| {
                let mut keys: Vec<_> = world.chunks.keys().copied().collect();
                keys.sort_unstable();
                let meshes = raster::blocks(world, &keys, images);
                keys.into_iter().zip(meshes).collect()
            })
        });
        self.standing = alone.collect();
        self.broken = broken;
    }

    fn around(&mut self, shot: &Shot, eye: Camera, origin: [f64; 3]) -> Around {
        let near = raster::chunks_near(&self.world, eye, shot.radius);
        let known = &self.chunks;
        let new: Vec<_> = near
            .iter()
            .copied()
            .filter(|key| !known.contains_key(key))
            .collect();
        let meshes = raster::blocks(&self.world, &new, &mut self.images);
        self.chunks.extend(new.into_iter().zip(meshes));

        let moved = |mesh: &mut Mesh, &(cx, cz): &(i32, i32), chunk: &Mesh| {
            let corner = [cx * 16, 0, cz * 16].map(f64::from);
            mesh.extend_moved(
                chunk,
                std::array::from_fn(|i| (corner[i] - origin[i]) as f32),
            );
        };
        let mut terrain = Mesh::default();
        terrain.reserve(near.iter().map(|key| &self.chunks[key]));
        for key in &near {
            moved(&mut terrain, key, &self.chunks[key]);
        }
        let mut images = self.images.clone();
        let seen = (eye, shot.radius);
        raster::displays(&self.world, &near, seen, origin, &mut terrain, &mut images);
        let standing = shot.broken.par_iter().zip(&self.standing);
        let standing = standing.map(|(broken, chunks)| {
            let mut mesh = Mesh::default();
            for (key, chunk) in chunks.iter().filter(|(key, _)| near.contains(key)) {
                moved(&mut mesh, key, chunk);
            }
            (broken.from, mesh)
        });
        Around {
            standing: standing.collect(),
            terrain,
            images,
        }
    }
}
