//! Shots without their bulk: smoke and splinters as columns of whole numbers, squeezed with zstd.
//!
//! A file is a run of parts, each after its length as four bytes. The first is JSON with the shot and
//! the shapes of the tables, the others are the tables. A table holds steps from row to row, the
//! lowest bytes of all its numbers first; its first column says which moment a row belongs to.
use std::fmt;
use std::marker::PhantomData;
use std::path::Path;
use std::process::Command;

use serde::de::{SeqAccess, Visitor, value::SeqAccessDeserializer};
use serde::{Deserialize, Deserializer};

use crate::effects::{Chunk, Sprite};
use crate::shot::Shot;

/// Whole numbers in a unit.
const SCALE: f64 = 1000.0;
/// Bytes of a number in a table.
const WIDTH: usize = 4;

#[derive(Deserialize)]
struct Header {
    shot: Shot,
    tables: Vec<Shape>,
}

/// What a table lists, the names and lengths of its fields, and how many rows and columns it has.
#[derive(Deserialize)]
struct Shape(String, Vec<(String, usize)>, [usize; 2]);

/// A list, or the number that stands for one kept in a table.
pub(crate) fn list_or_zero<'de, D, T>(from: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Either<T>(PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for Either<T> {
        type Value = Vec<T>;

        fn expecting(&self, to: &mut fmt::Formatter) -> fmt::Result {
            to.write_str("a list or 0")
        }

        fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
            Ok(Vec::new())
        }

        fn visit_seq<A: SeqAccess<'de>>(self, list: A) -> Result<Self::Value, A::Error> {
            Vec::deserialize(SeqAccessDeserializer::new(list))
        }
    }

    from.deserialize_any(Either(PhantomData))
}

/// The fields of one row by their names.
struct Row<'a> {
    fields: &'a [(String, usize)],
    values: &'a [i64],
}

impl Row<'_> {
    fn find<const N: usize>(&self, name: &str) -> Option<[f64; N]> {
        let mut at = 0;
        for (field, length) in self.fields {
            let length = (*length).max(1);
            if field == name {
                let values = self.values.get(at..at + length)?.first_chunk::<N>()?;
                return Some(values.map(|v| v as f64 / SCALE));
            }
            at += length;
        }
        None
    }

    fn need<const N: usize>(&self, name: &str) -> Result<[f64; N], String> {
        self.find(name)
            .ok_or_else(|| format!("a packed table lacks {name}"))
    }

    fn sprite(&self) -> Result<Sprite, String> {
        Ok(Sprite {
            texture: self.need::<1>("texture")?[0] as usize,
            at: self.need("at")?,
            size: self.need("size")?,
            turn: self.find("turn").map_or(0.0, |[turn]| turn),
            along: self.find("along"),
            color: self.need("color")?.map(|v| v as f32),
            opacity: self.need::<1>("opacity")?[0] as f32,
            glow: self.find("glow").map_or(0.0, |[glow]| glow as f32),
        })
    }

    fn chunk(&self) -> Result<Chunk, String> {
        Ok(Chunk {
            texture: self.need::<1>("texture")?[0] as usize,
            at: self.need("at")?,
            size: self.need("size")?,
            turn: self.find("turn").unwrap_or_default(),
            piece: self.need("piece")?.map(|v| v as f32),
        })
    }
}

/// Reads a packed shot from a file; needs the program `zstd`.
pub fn read(path: &Path) -> Result<Shot, String> {
    let wrong = |e: &dyn fmt::Display| format!("unpack {}: {e}", path.display());
    let got = Command::new("zstd")
        .arg("-dcq")
        .arg(path)
        .output()
        .map_err(|e| wrong(&e))?;
    if !got.status.success() {
        return Err(wrong(&String::from_utf8_lossy(&got.stderr).trim()));
    }
    parse(&got.stdout).map_err(|e| wrong(&e))
}

fn parse(mut bytes: &[u8]) -> Result<Shot, String> {
    let header: Header =
        serde_json::from_slice(next(&mut bytes)?).map_err(|e| format!("invalid shot: {e}"))?;
    let mut shot = header.shot.checked()?;
    for Shape(kind, fields, [rows, columns]) in &header.tables {
        let table = next(&mut bytes)?;
        let count = rows * columns;
        let width: usize = fields.iter().map(|(_, length)| (*length).max(1)).sum();
        if table.len() != count * WIDTH || width + 1 != *columns {
            return Err(format!("a table of {kind} is broken"));
        }
        let step = |at: usize| {
            i64::from(i32::from_le_bytes(std::array::from_fn(|byte| {
                table[byte * count + at]
            })))
        };
        let mut values = vec![0; *columns];
        for row in 0..*rows {
            for (column, value) in values.iter_mut().enumerate() {
                *value += step(column * rows + row);
            }
            let row = Row {
                fields,
                values: &values[1..],
            };
            let frame = usize::try_from(values[0])
                .ok()
                .and_then(|moment| shot.effects.frames.get_mut(moment))
                .ok_or("a packed row belongs to no moment")?;
            match kind.as_str() {
                "sprites" => frame.sprites.push(row.sprite()?),
                "chunks" => frame.chunks.push(row.chunk()?),
                other => return Err(format!("unknown table {other:?}")),
            }
        }
    }
    Ok(shot)
}

fn next<'a>(bytes: &mut &'a [u8]) -> Result<&'a [u8], String> {
    let cut = "a packed shot ends too early";
    let (length, rest) = bytes.split_first_chunk().ok_or(cut)?;
    let (part, rest) = rest
        .split_at_checked(u32::from_le_bytes(*length) as usize)
        .ok_or(cut)?;
    *bytes = rest;
    Ok(part)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(bytes: &[u8]) -> Vec<u8> {
        [&(bytes.len() as u32).to_le_bytes(), bytes].concat()
    }

    /// Two rows of splinters: the moments 0 and 2, texture 1, then place, size and piece.
    fn packed() -> Vec<u8> {
        let header = br#"{"name": "a.json", "shot": {"world": "w",
            "camera": {"x": 0, "y": 0, "z": 0},
            "effects": {"textures": ["t"], "frames": [{"sprites": 0, "chunks": 0}, {}, {"chunks": 0}]}},
            "tables": [["chunks", [["texture", 0], ["id", 0], ["at", 3], ["size", 3], ["piece", 3]], [2, 12]]]}"#;
        let first = [0, 1000, 7000, 1500, -2000, 0, 500, 500, 500, 0, 250, 1000];
        let second = [2, 1000, 7000, 1250, -2000, 0, 500, 500, 500, 0, 250, 1000];
        let steps: Vec<i32> = (0..12)
            .flat_map(|column| [first[column], second[column] - first[column]])
            .collect();
        let bytes: Vec<u8> = (0..WIDTH)
            .flat_map(|byte| steps.iter().map(move |v| v.to_le_bytes()[byte]))
            .collect();
        [part(header), part(&bytes)].concat()
    }

    #[test]
    fn splinters_come_back_from_their_columns() {
        let shot = parse(&packed()).unwrap();
        let frames = &shot.effects.frames;
        assert_eq!([0, 1, 2].map(|i| frames[i].chunks.len()), [1, 0, 1]);
        let chunk = &frames[2].chunks[0];
        assert_eq!((chunk.texture, chunk.at), (1, [1.25, -2.0, 0.0]));
        assert_eq!((chunk.size, chunk.piece), ([0.5; 3], [0.0, 0.25, 1.0]));
        assert_eq!(shot.frames(), 3);
    }

    #[test]
    fn a_shot_that_was_cut_short_is_refused() {
        let whole = packed();
        assert!(parse(&whole[..whole.len() - 1]).is_err());
        assert!(parse(&whole[..2]).is_err());
    }
}
