//! Baked light in bricks that stay where they are in the world, so that clips of one place share them.
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::raster::{BRICK, LATTICES, PROBE, middle};
use crate::shot::Shot;
use crate::weather::Weather;

/// Bytes of one brick.
pub const SIZE: usize = PROBE as usize * (BRICK[0] * BRICK[1] * BRICK[2]) as usize;
/// How far from a brick a missing block still changes its light, in blocks.
const TOUCH: i64 = 8;
/// Bricks that stay in memory, and those that stay in the folder.
const KEPT: usize = (256 << 20) / SIZE;
const FILED: usize = (1 << 30) / SIZE;

/// A brick of a lattice: which lattice it is and its first corner in the world, in blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Brick {
    pub lattice: usize,
    pub corner: [i64; 3],
}

impl Brick {
    /// Where the light of the brick comes from differs with this block.
    fn feels(&self, block: [i32; 3]) -> bool {
        let step = LATTICES[self.lattice].0 as i64;
        (0..3).all(|i| {
            let from = self.corner[i] - TOUCH;
            let to = self.corner[i] + i64::from(BRICK[i]) * step + TOUCH;
            (from..to).contains(&i64::from(block[i]))
        })
    }
}

/// What the light of a clip depends on.
pub struct Setting {
    /// A place in the middle of what is seen.
    pub middle: [f64; 3],
    common: u64,
    missing: Vec<[i32; 3]>,
}

impl Setting {
    /// The name of the light in a brick: the same light has the same name in any run.
    fn name(&self, brick: Brick) -> u64 {
        let mut all = DefaultHasher::new();
        (self.common, brick).hash(&mut all);
        let near = self.missing.iter().filter(|block| brick.feels(**block));
        near.for_each(|block| block.hash(&mut all));
        all.finish()
    }
}

/// Light that has been baked before, in memory and in a folder.
#[derive(Default)]
pub struct Baked {
    folder: Option<PathBuf>,
    known: FxHashMap<u64, Vec<u8>>,
    world: Option<(PathBuf, u64)>,
}

impl Baked {
    pub fn new(folder: Option<PathBuf>) -> Result<Self, String> {
        if let Some(folder) = &folder {
            std::fs::create_dir_all(folder)
                .map_err(|e| format!("create {}: {e}", folder.display()))?;
        }
        Ok(Self {
            folder,
            ..Self::default()
        })
    }

    /// What the light of `shot` depends on.
    pub fn setting(&mut self, shot: &Shot, assets: Option<&Path>) -> Result<Setting, String> {
        let world = match &self.world {
            Some((path, mark)) if *path == shot.world => *mark,
            _ => {
                let mark = mark(&shot.world)?;
                self.world = Some((shot.world.clone(), mark));
                mark
            }
        };
        let mut all = DefaultHasher::new();
        (world, env!("CARGO_PKG_VERSION"), shot.radius.to_bits()).hash(&mut all);
        shot.light.sun.map(f64::to_bits).hash(&mut all);
        let Weather {
            clouds,
            wet,
            white,
            dark,
            ..
        } = shot.weather;
        [clouds, wet, white, dark].map(f32::to_bits).hash(&mut all);
        if let Some(file) = assets.and_then(|path| path.metadata().ok()) {
            (file.len(), file.modified().ok()).hash(&mut all);
        }
        let blasts = shot.broken.iter();
        let mut missing: Vec<_> = blasts.flat_map(|blast| &blast.blocks).copied().collect();
        missing.sort_unstable();
        missing.dedup();
        Ok(Setting {
            middle: middle(shot),
            common: all.finish(),
            missing,
        })
    }

    /// Light of `bricks` one after another, with zeros where it has to be baked, and the numbers of
    /// those bricks.
    pub fn find(&mut self, setting: &Setting, bricks: &[Brick]) -> (Vec<u8>, Vec<usize>) {
        if self.known.len() > KEPT {
            self.known.clear();
        }
        let mut light = vec![0; bricks.len() * SIZE];
        let (known, folder) = (&self.known, self.folder.as_deref());
        let places = light.par_chunks_exact_mut(SIZE).zip(bricks);
        let missing = places.enumerate().filter_map(|(number, (place, brick))| {
            let name = setting.name(*brick);
            if let Some(found) = known.get(&name) {
                place.copy_from_slice(found);
                return None;
            }
            let found = folder.and_then(|folder| std::fs::read(file(folder, name)).ok());
            match found.filter(|found| found.len() == SIZE) {
                Some(found) => place.copy_from_slice(&found),
                None => return Some(number),
            }
            None
        });
        let missing = missing.collect();
        (light, missing)
    }

    /// Remembers the light of those `numbers` that were just baked.
    pub fn keep(
        &mut self,
        setting: &Setting,
        bricks: &[Brick],
        numbers: &[usize],
        light: &[u8],
    ) -> Result<(), String> {
        let named = numbers.iter().map(|&number| {
            let brick = &light[number * SIZE..][..SIZE];
            (setting.name(bricks[number]), brick.to_vec())
        });
        let named: Vec<_> = named.collect();
        if let Some(folder) = &self.folder {
            named.par_iter().try_for_each(|(name, brick)| {
                let whole = file(folder, *name);
                let part = whole.with_extension(format!("{}.part", std::process::id()));
                std::fs::write(&part, brick)
                    .and_then(|()| std::fs::rename(&part, &whole))
                    .map_err(|e| format!("write {}: {e}", whole.display()))
            })?;
        }
        self.known.extend(named);
        Ok(())
    }

    /// Removes the oldest bricks from the folder when there are too many.
    pub fn tidy(&self) -> Result<(), String> {
        let Some(folder) = &self.folder else {
            return Ok(());
        };
        let list = folder
            .read_dir()
            .map_err(|e| format!("read {}: {e}", folder.display()))?;
        let mut files: Vec<(SystemTime, PathBuf)> = list
            .filter_map(|entry| {
                let entry = entry.ok()?;
                let path = entry.path();
                let ours = path.extension()? == "light";
                ours.then_some((entry.metadata().ok()?.modified().ok()?, path))
            })
            .collect();
        files.sort_unstable();
        for (_, path) in &files[..files.len().saturating_sub(FILED)] {
            // Another run may have removed it already.
            let _ = std::fs::remove_file(path);
        }
        Ok(())
    }
}

fn file(folder: &Path, name: u64) -> PathBuf {
    folder.join(format!("{name:016x}.light"))
}

/// A number that differs for worlds with different blocks, wherever they lie.
fn mark(world: &Path) -> Result<u64, String> {
    let wrong = |e| format!("read {}: {e}", world.display());
    let regions = world.join("region").read_dir().map_err(wrong)?;
    let mut paths: Vec<_> = regions
        .filter_map(|entry| Some(entry.ok()?.path()))
        .collect();
    paths.sort_unstable();
    let marks = paths.par_iter().map(|path| {
        let mut all = DefaultHasher::new();
        path.file_name().hash(&mut all);
        std::fs::read(path)?.hash(&mut all);
        Ok(all.finish())
    });
    let marks: std::io::Result<Vec<u64>> = marks.collect();
    let mut all = DefaultHasher::new();
    marks.map_err(wrong)?.hash(&mut all);
    Ok(all.finish())
}

#[cfg(test)]
impl Setting {
    pub fn without(missing: Vec<[i32; 3]>) -> Self {
        Self {
            middle: [0.0, 4.0, 0.0],
            common: 0,
            missing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_is_found_again_by_the_next_run() {
        let folder = std::env::temp_dir().join(format!("mc-render-baked-{}", std::process::id()));
        let setting = Setting::without(Vec::new());
        let bricks = [0, 1].map(|lattice| Brick {
            lattice,
            corner: [0; 3],
        });
        let mut first = Baked::new(Some(folder.clone())).unwrap();
        assert_eq!(first.find(&setting, &bricks).1, [0, 1]);
        let light = [vec![0; SIZE], vec![7; SIZE]].concat();
        first.keep(&setting, &bricks, &[1], &light).unwrap();
        let mut next = Baked::new(Some(folder.clone())).unwrap();
        assert_eq!(next.find(&setting, &bricks), (light, vec![0]));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_missing_block_changes_only_the_light_near_it() {
        let whole = Setting::without(Vec::new());
        let pierced = Setting::without(vec![[20, 64, -3]]);
        let same = |lattice, corner| {
            let brick = Brick { lattice, corner };
            whole.name(brick) == pierced.name(brick)
        };
        assert!(!same(0, [16, 64, -16]));
        assert!(!same(0, [0, 64, -16]));
        assert!(!same(1, [0, 64, -64]));
        assert!(same(0, [32, 64, -16]));
        assert!(same(0, [16, 80, -16]));
        assert!(same(1, [64, 64, -64]));
    }
}
