# mc-render

Fast, standalone, headless Rust 3D renderer for Minecraft 1.21+ Anvil worlds (`.zip` map packages or `.mca` directories) using real Minecraft & modpack blockstates, JSON block models, and PNG textures.

## Features

- **Real Minecraft & mod assets (`render-assets.zip`)**: resolves `variants` and `multipart` (`OR`/`AND`/`|`), model `parent` chains, `#ref` textures, Mojang `BlockModelRotation` X/Y + `uvlock`, arbitrary element rotations with `rescale`, animated PNG strips, biome tints, fluids, and `builtin/entity` fallbacks.
- **Vanilla-accurate lighting**: reads Anvil `SkyLight`/`BlockLight` nibble arrays or runs exact 15-level 3D BFS propagation (including invisible `minecraft:light` sources), Mojang `LightTexture` 16×16 LUT, `ClientLevel.getShade`, and 4-corner smooth lighting & vertex AO.
- **Entities & atmosphere**: renders `minecraft:block_display` entities (`Pos`, `Rotation`, `transformation`, `brightness`), Overworld sky dome, 3D Fancy clouds (`clouds.png`), distance fog, and adaptive 2×2 edge anti-aliasing.
- **Zero-dependency static binary**: 100% pure-Rust crates (~1.2 MB stripped) with a persistent JSON-lines stdio worker mode (bounded LRU world cache) and a one-shot CLI mode.

## Usage

### Persistent stdio worker

```bash
mc-render --assets /assets/render-assets.zip
```

Reads one JSON request per line on `stdin` and writes one JSON response per line on `stdout` (diagnostics on `stderr` only):

```json
{"id":"shot-1","packagePath":"/data/map.zip","mapId":"cache","camera":{"x":60.5,"y":72.62,"z":1.5,"yaw":82,"pitch":2,"fov":75,"width":1280,"height":720}}
```

```json
{"id":"shot-1","ok":true,"pngBase64":"..."}
```

When `--assets` is omitted, `mc-render` probes `MC_RENDER_ASSETS`, `CP_RENDER_ASSETS`, and `/assets/render-assets.zip`.

### One-shot CLI render

```bash
mc-render render \
  --assets render-assets.zip \
  --world cache.zip \
  --out shot.png \
  --x 60.5 --y 72.62 --z 1.5 --yaw 82 --pitch 2 --fov 75 --width 1280 --height 720
```

## License

MIT
