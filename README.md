# mc-render

Fast, standalone, headless Rust 3D renderer for Minecraft 1.21+ Anvil worlds (`.zip` map packages or `.mca` directories) using real Minecraft & modpack blockstates, JSON block models, and PNG textures.

## Features

- **Real Minecraft & mod assets (`render-assets.zip`)**: resolves `variants` and `multipart` (`OR`/`AND`/`|`), model `parent` chains, `#ref` textures, Mojang `BlockModelRotation` X/Y + `uvlock`, arbitrary element rotations with `rescale`, animated PNG strips, biome tints, fluids, and `builtin/entity` fallbacks.
- **Vanilla-accurate lighting**: reads Anvil `SkyLight`/`BlockLight` nibble arrays or runs exact 15-level 3D BFS propagation (including invisible `minecraft:light` sources), Mojang `LightTexture` 16×16 LUT, `ClientLevel.getShade`, and 4-corner smooth lighting & vertex AO.
- **Entities & atmosphere**: renders `block_display`, `item_display`, and `text_display` entities (`Pos`, `Rotation`, `transformation`, `brightness`, `billboard`, `see_through`), Overworld sky dome, 3D Fancy clouds (`clouds.png`), distance fog, and adaptive 2×2 edge anti-aliasing. Item displays resolve item models (block parents, `builtin/generated` sprite extrusion) with per-mode `display` transforms; text displays shape vanilla JSON components with the default bitmap font (`line_width` wrap, alignment, background, `text_opacity`) at the vanilla 1/40-block scale.
- **Zero-dependency static binary**: 100% pure-Rust crates (~1.2 MB stripped) with a persistent JSON-lines stdio worker mode (bounded LRU world cache) and a one-shot CLI mode.

## Usage

### Persistent stdio worker

```bash
mc-render --assets /assets/render-assets.zip
```

Reads one JSON request per line on `stdin` and writes one JSON response per line on `stdout`:

```json
{"id":"shot-1","packagePath":"/data/map.zip","mapId":"cache","camera":{"x":60.5,"y":72.62,"z":1.5,"yaw":82,"pitch":2,"fov":75,"width":1280,"height":720}}
```

```json
{"id":"shot-1","ok":true,"pngBase64":"..."}
```

Successful responses may include a `warnings` array describing chunks or sections that could not be loaded, or an unknown chunk DataVersion. When loading fails and leaves no renderable terrain, the response has `ok: false` and an `error` string. Genuine empty worlds still render. The loader supports gzip, zlib and uncompressed Anvil chunks, including external `c.<x>.<z>.mcc` files stored alongside their region.

When `--assets` is omitted, `mc-render` probes `MC_RENDER_ASSETS`, `CP_RENDER_ASSETS`, and `/assets/render-assets.zip`.

Item frames, paintings and posed armor stands are rendered from entity chunks. For painting artwork, include the `assets/<namespace>/textures/painting/` textures in the asset pack, with `data/<namespace>/painting_variant/` definitions for custom variant sizes. Frames with a filled map use the item sprite.

The `camera` object also accepts two optional fields:

- `timeOfDay`: Minecraft day ticks (`0` sunrise, `6000` noon, `12000` sunset, `18000` midnight; values wrap modulo 24000). It sets the sky colour, the sun, moon and stars, and the sky-light level of the lightmap as the vanilla client computes it. Block light does not change, so torches and lamps stand out at night. `nightVision` still lifts dark places to the same floor as in daytime.
- `weather`: `clear` (default), `rain` or `thunder`. Rain and thunder darken the sky light, grey the sky, fog and clouds and hide the sun and moon. There are no rain particles.

Without `timeOfDay` the shot keeps the daytime sky without a sun, and without both fields the output is identical to v0.5.0. `timeOfDay: 6000` draws the noon sun, and `weather` alone uses noon. The one-shot CLI has `--time-of-day <ticks>` and `--weather clear|rain|thunder`.

A worker response may include `entityWarnings` with counts of skipped entities and missing painting textures. `displayLimitExceeded` counts displays skipped or truncated by geometry, count or text memory limits. `overlayLayersDropped` counts see-through text intersections discarded beyond the nearest eight layers per ray sample. `ignoredCustomModelData` and `unsupportedItemComponents` count item displays rendered with an approximation for their stack components.

Text displays resolve translation keys through `assets/minecraft/lang/en_us.json` and use the component's fallback text when a key is absent. For Unicode glyphs outside the bitmap sheets, include the `unihex` provider and its ZIP or HEX data in the font stack.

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

### Interactive worker shots

Set `camera.raster` to true to reuse a software mesh across shots of the same
scene and lighting. The worker returns `renderer` (`raster` or `ray`). Raster
uses one lighting sample per face and no supersampling. Unsupported geometry
(including fluids and OBJ meshes) and scenes over 700,000 terrain faces use
the ray path. The default remains ray tracing. Frames go up to 3840×2160;
the ray path refuses frames above 1920×1080.

`cameraBlock` identifies the cell at the rendered eye. With `camera.avoidSolid`
the worker searches up to 384 cells upwards for air, preserving the fractional
eye height and angles, and reports the original xyz as `adjustedFrom` on a move.
`camera.displayCullDistance` sets a minimum display visibility distance in
blocks (0–256). Zero preserves the display's own range.

### Full spherical panoramas

Pass `--panorama --width 2560` to `mc-render render`, or set `camera.panorama: true` in a worker request. The PNG is an equirectangular 360° × 180° sphere. Width is rounded down to an even number (64–3840), height is half the width. The center faces the requested Minecraft yaw at the horizon. Longitude increases to the right. The top is straight up. Pitch and FOV are initial viewer settings. The response includes `projection: "equirectangular"` and omits the perspective ray basis.

Panoramas default to cached raster geometry in the worker. Set `raster: false` to force tracing. Unsupported meshes fall back to the slower ray path.

### Image delivery

Use a `.webp` output name for fast WebP (quality 90, method 0, single thread), or `.png` for lossless output. The CLI defaults to WebP without an extension. Workers accept `camera.format` of `webp` (returns `webpBase64`) or `png` (returns `pngBase64`, also the default for legacy clients). The CP uses lossless masters internally for comparisons and PNG downloads. `mc-render encode-webp [quality]` converts a single RGB/RGBA PNG on stdin to WebP on stdout without loading the world. An idle client may send `{"id":…,"trim":true}`: the worker frees its cached terrain mesh and returns unused heap to the OS, keeps loaded scenes, and answers `{"id":…,"ok":true}`. The next shot rebuilds the mesh.
