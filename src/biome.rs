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

/// Temperature and downfall of a biome id (`minecraft:desert` or a bare name),
/// mirroring the vanilla biome JSONs. Feeds the `colormap/*.png` lookup; unknown
/// biomes (datapack, mod) read as plains. Values are clamped to 0..=1 at lookup.
pub fn biome_climate(id: &str) -> (f32, f32) {
    let name = id.rsplit_once(':').map_or(id, |(_, n)| n);
    match name {
        "plains" | "sunflower_plains" | "beach" => (0.8, 0.4),
        "mushroom_fields" => (0.9, 1.0),
        "forest" | "flower_forest" | "dark_forest" => (0.7, 0.8),
        "birch_forest" | "old_growth_birch_forest" => (0.6, 0.6),
        "taiga" | "old_growth_spruce_taiga" => (0.25, 0.8),
        "old_growth_pine_taiga" => (0.3, 0.8),
        "snowy_taiga" => (-0.5, 0.4),
        "snowy_plains" | "ice_spikes" => (0.0, 0.5),
        "snowy_beach" => (0.05, 0.3),
        "snowy_slopes" => (-0.3, 0.9),
        "grove" => (-0.2, 0.8),
        "frozen_peaks" | "jagged_peaks" => (-0.7, 0.9),
        "desert" | "badlands" | "eroded_badlands" | "wooded_badlands" => (2.0, 0.0),
        "savanna" | "savanna_plateau" | "windswept_savanna" => (2.0, 0.0),
        "jungle" | "bamboo_jungle" => (0.95, 0.9),
        "sparse_jungle" => (0.95, 0.8),
        "swamp" => (0.8, 0.9),
        "mangrove_swamp" => (0.8, 0.9),
        "windswept_hills" | "windswept_gravelly_hills" | "windswept_forest" => (0.2, 0.3),
        "stony_peaks" => (1.0, 0.3),
        "meadow" => (0.5, 0.8),
        "cherry_grove" => (0.5, 0.8),
        "pale_garden" => (0.9, 0.4),
        "stony_shore" => (0.2, 0.3),
        "nether_wastes" | "soul_sand_valley" | "crimson_forest" | "warped_forest"
        | "basalt_deltas" => (2.0, 0.0),
        _ => (0.8, 0.4),
    }
}

/// Biomes whose vanilla grass/foliage colour is a fixed override or a modifier
/// (badlands, swamps, dark forest): keep the hardcoded colours, not the colormap.
pub fn has_fixed_tint(id: &str) -> bool {
    let name = id.rsplit_once(':').map_or(id, |(_, n)| n);
    matches!(
        name,
        "badlands"
            | "eroded_badlands"
            | "wooded_badlands"
            | "swamp"
            | "mangrove_swamp"
            | "dark_forest"
    )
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
    fn fixed_tint_biomes_skip_the_colormap() {
        assert!(has_fixed_tint("minecraft:swamp") && has_fixed_tint("badlands"));
        assert!(!has_fixed_tint("minecraft:plains"));
        assert_eq!(biome_climate("minecraft:savanna"), (2.0, 0.0));
        assert_eq!(biome_climate("meadow"), (0.5, 0.8));
    }

    #[test]
    fn biome_climate_covers_the_tinted_biomes() {
        assert_eq!(biome_climate("minecraft:plains"), (0.8, 0.4));
        assert_eq!(biome_climate("desert"), (2.0, 0.0));
        assert_eq!(biome_climate("modpack:strange"), (0.8, 0.4));
    }

    #[test]
    fn redstone_wire_colour_matches_vanilla_endpoints() {
        let off = redstone_color(0);
        assert!((off[0] - 0.3).abs() < 1e-6 && off[1] == 0.0 && off[2] == 0.0);
        let on = redstone_color(15);
        assert!((on[0] - 1.0).abs() < 1e-6 && (on[1] - 0.2).abs() < 1e-6 && on[2] == 0.0);
    }
}
