//! Vanilla 1.21 biome colours: grass, foliage and water tints per biome id.
//!
//! Values are the client results of the grass/foliage colormaps for each biome's
//! temperature and downfall, plus the per-biome overrides, as sRGB triples.

/// Tint colours of one biome.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiomeColors {
    pub grass: [f32; 3],
    pub foliage: [f32; 3],
    pub water: [f32; 3],
}

const fn rgb(hex: u32) -> [f32; 3] {
    [
        ((hex >> 16) & 0xff) as f32 / 255.0,
        ((hex >> 8) & 0xff) as f32 / 255.0,
        (hex & 0xff) as f32 / 255.0,
    ]
}

const WATER: u32 = 0x3f76e4;
const WATER_COLD: u32 = 0x3d57d6;
const WATER_FROZEN: u32 = 0x3938c9;

pub const PLAINS: BiomeColors = BiomeColors {
    grass: rgb(0x91bd59),
    foliage: rgb(0x77ab2f),
    water: rgb(WATER),
};

const fn colors(grass: u32, foliage: u32, water: u32) -> BiomeColors {
    BiomeColors {
        grass: rgb(grass),
        foliage: rgb(foliage),
        water: rgb(water),
    }
}

/// Colours of a biome id (`minecraft:desert` or a bare name); unknown biomes
/// (datapack, mod) use the plains colours.
pub fn biome_colors(id: &str) -> BiomeColors {
    let name = id.rsplit_once(':').map_or(id, |(_, n)| n);
    match name {
        "plains" | "sunflower_plains" | "river" | "ocean" | "deep_ocean" | "beach"
        | "stony_shore" | "mushroom_fields" | "the_void" => match name {
            "mushroom_fields" => colors(0x55c93f, 0x2bbb0f, WATER),
            _ => PLAINS,
        },
        "forest" | "flower_forest" | "birch_forest" | "old_growth_birch_forest" => {
            colors(0x79c05a, 0x59ae30, WATER)
        }
        "dark_forest" => colors(0x507a32, 0x59ae30, WATER),
        "taiga" | "old_growth_pine_taiga" | "old_growth_spruce_taiga" => {
            colors(0x86b783, 0x68a464, WATER)
        }
        "snowy_taiga" => colors(0x80b497, 0x60a17b, WATER_COLD),
        "snowy_plains" | "ice_spikes" | "snowy_beach" | "snowy_slopes" | "grove" => {
            colors(0x80b497, 0x60a17b, WATER_COLD)
        }
        "frozen_peaks" | "jagged_peaks" => colors(0x80b497, 0x60a17b, WATER),
        "frozen_river" | "frozen_ocean" | "deep_frozen_ocean" => {
            colors(0x80b497, 0x60a17b, WATER_FROZEN)
        }
        "cold_ocean" | "deep_cold_ocean" => colors(0x8eb971, 0x71a74d, WATER_COLD),
        "lukewarm_ocean" | "deep_lukewarm_ocean" => colors(0x8ab689, 0x6da36b, 0x45adf2),
        "warm_ocean" => colors(0x8ab689, 0x6da36b, 0x43d5ee),
        "desert" | "savanna" | "savanna_plateau" | "windswept_savanna" | "nether_wastes"
        | "soul_sand_valley" | "crimson_forest" | "warped_forest" | "basalt_deltas" => {
            colors(0xbfb755, 0xaea42a, WATER)
        }
        "badlands" | "eroded_badlands" | "wooded_badlands" => colors(0x90814d, 0x9e811a, WATER),
        "jungle" | "bamboo_jungle" | "sparse_jungle" => colors(0x59c93c, 0x30bb0b, WATER),
        "swamp" => colors(0x6a7039, 0x6a7039, 0x617b64),
        "mangrove_swamp" => colors(0x6a7039, 0x8db127, 0x3a7a6a),
        "windswept_hills" | "windswept_gravelly_hills" | "windswept_forest" | "stony_peaks" => {
            colors(0x8ab689, 0x6da36b, WATER)
        }
        "meadow" => colors(0x83bb6d, 0x63a948, 0x0e4ecf),
        "cherry_grove" => colors(0xb6db61, 0xb6db61, 0x5db7ef),
        "pale_garden" => colors(0x778272, 0x878d76, 0x76889d),
        _ => PLAINS,
    }
}

/// Redstone wire colour for a `power` of 0..=15 (vanilla `RedStoneWireBlock.getColorForPower`).
pub fn redstone_color(power: u8) -> [f32; 3] {
    let f = f32::from(power.min(15)) / 15.0;
    let r = f * 0.6 + if f > 0.0 { 0.4 } else { 0.3 };
    let g = (f * f * 0.7 - 0.5).clamp(0.0, 1.0);
    let b = (f * f * 0.6 - 0.7).clamp(0.0, 1.0);
    [r.clamp(0.0, 1.0), g, b]
}

/// Stem colour for an `age` of 0..=7 (vanilla `StemBlock` tint).
pub fn stem_color(age: u8) -> [f32; 3] {
    let age = f32::from(age.min(7));
    [
        age * 32.0 / 255.0,
        (255.0 - age * 8.0) / 255.0,
        age * 4.0 / 255.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biome_colours_differ_and_unknown_is_plains() {
        assert_ne!(biome_colors("minecraft:desert").grass, PLAINS.grass);
        assert_ne!(biome_colors("swamp").water, PLAINS.water);
        assert_eq!(biome_colors("modpack:strange").grass, PLAINS.grass);
    }

    #[test]
    fn redstone_wire_colour_matches_vanilla_endpoints() {
        let off = redstone_color(0);
        assert!((off[0] - 0.3).abs() < 1e-6 && off[1] == 0.0 && off[2] == 0.0);
        let on = redstone_color(15);
        assert!((on[0] - 1.0).abs() < 1e-6 && (on[1] - 0.2).abs() < 1e-6 && on[2] == 0.0);
    }
}
