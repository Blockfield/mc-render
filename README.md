# mc-render

Fast, standalone, headless Rust 3D renderer for Minecraft 1.21+ Anvil worlds (`.zip` map packages or `.mca` directories) using real Minecraft & modpack blockstates, JSON block models, and PNG textures.

| Day (`timeOfDay: 6000`) | Night (`timeOfDay: 18000`) |
| :---: | :---: |
| ![Daytime city render with modded blocks and fog](docs/images/city-day.webp) | ![Nighttime city render with vanilla lightmap and starry sky](docs/images/city-night.webp) |

*`block_display` rotated/scaled geometry and `text_display` Unicode rendering:*

![Rotated block_display crane and floating text_display over water](docs/images/displays-crane.webp)

## Quick start

```bash
mc-render render \
  --assets render-assets.zip \
  --world world.zip \
  --out shot.webp \
  --x 60.5 --y 72.62 --z 1.5 --yaw 82 --pitch 2 --fov 75 --width 1280 --height 720
```

Pass `--time-of-day <ticks>` (`0` sunrise, `6000` noon, `12000` sunset, `18000` midnight) and `--weather clear|rain|thunder`, or `--panorama --width 2560` for an equirectangular 360° × 180° sphere.

## Capabilities

| Area | Details |
| :--- | :--- |
| **Assets & models** | Resolves vanilla and modpack `render-assets.zip`: `variants` and `multipart` (`OR`/`AND`/`\|`), model `parent` chains, `#ref` textures, Mojang `BlockModelRotation` X/Y + `uvlock`, arbitrary element rotations with `rescale`, animated PNG strips, biome tints, fluids, and `builtin/entity` fallbacks. |
| **Lighting & atmosphere** | Reads Anvil `SkyLight`/`BlockLight` nibble arrays or runs exact 15-level 3D BFS propagation (including invisible `minecraft:light` sources), Mojang `LightTexture` 16×16 LUT, `ClientLevel.getShade`, 4-corner smooth lighting & vertex AO, Overworld sky dome, sun/moon/stars, 3D Fancy clouds (`clouds.png`), distance fog, and adaptive 2×2 edge AA. |
| **Entities & displays** | Renders `block_display`, `item_display`, and `text_display` (`Pos`, `Rotation`, `transformation`, `brightness`, `billboard`, `see_through`), plus item frames (including filled maps), paintings (`assets/<ns>/textures/painting/` and `data/<ns>/painting_variant/`), and posed armor stands. Item displays resolve block parents and `builtin/generated` sprite extrusion; text displays support `en_us.json` translation keys and `unihex` Unicode glyphs at the vanilla 1/40-block scale. |
| **World formats** | Reads `.zip` map packages and `.mca` directories with gzip, zlib, and uncompressed Anvil chunks, including external `c.<x>.<z>.mcc` files. Genuine empty worlds still render. |
| **Runtime & output** | Single ~1.2 MB stripped pure-Rust binary (zero external runtime dependencies). Outputs WebP (quality 90, method 0; CLI default without extension) or lossless PNG, in both ray-traced (up to 1920×1080) and cached software raster (up to 3840×2160) modes. |

## Install

Download a prebuilt static Linux binary (`mc-render-linux-amd64` or `mc-render-linux-arm64`, verified with `SHA256SUMS`) from [GitHub Releases](https://github.com/Blockfield/mc-render/releases/latest):

```bash
curl -LO https://github.com/Blockfield/mc-render/releases/latest/download/mc-render-linux-amd64
chmod +x mc-render-linux-amd64
sudo mv mc-render-linux-amd64 /usr/local/bin/mc-render
```

Or build from source (Rust 2024 edition):

```bash
cargo install --locked --git https://github.com/Blockfield/mc-render.git
```

## Persistent stdio worker

For automated pipelines and web services, run `mc-render` as a persistent JSON-lines worker with a bounded LRU world cache:

```bash
mc-render --assets /assets/render-assets.zip
```

When `--assets` is omitted, `mc-render` probes `MC_RENDER_ASSETS`, `CP_RENDER_ASSETS`, and `/assets/render-assets.zip`.

**Request (one JSON object per line on `stdin`):**

```json
{"id":"shot-1","packagePath":"/data/map.zip","mapId":"cache","camera":{"x":60.5,"y":72.62,"z":1.5,"yaw":82,"pitch":2,"fov":75,"width":1280,"height":720}}
```

**Response (one JSON object per line on `stdout`):**

```json
{"id":"shot-1","ok":true,"pngBase64":"..."}
```

Successful responses also carry `timings`: `loadMs` (scene lookup or load), `scene` (`"hit"` for a cached scene, `"extended"` when a cached scene read the chunks a new camera needs, `"incremental"` when only changed chunks were reloaded, `"full"`), `changedChunks` (chunks read by `extended` or `incremental`), `incrementalFallback` (why a cached scene of the same map could not be updated in place; that scene is then dropped), `renderMs`, `encodeMs`, and for raster shots `raster` (`meshMs`, `drawMs`, `sectionsBuilt`, `sectionsCached`, `sectionsStreamed`, `faces`, `meshMib`).

`mapId` names the map a package belongs to. A new package of the same map whose drawn content changed in at most 512 chunks (and not in track curves) is loaded incrementally: only those chunks are decoded, and light is recomputed around them, so a shot after an edit costs about as much as a cached one. A chunk counts as changed by what a frame draws: blocks and biomes by cell (palette order and bit width do not count), vanilla block entities and signs by the keys the renderer reads, entities without motion, fall and health state, `fabric:attachments` only by track curves. Save timestamps, heightmaps, light, and the order of block entities and entities do not count. A full reload names the changed tags in `incrementalFallback`, e.g. `798 changed chunks (limit 512) (block_entities 465, sections 12)`.

`deadlineMs` (top level, optional) bounds a shot from receipt to response. Such a shot reads the chunks within 96 blocks first and the rest of its view only when that fits, meshes sections near-first and stops meshing new ones once the deadline (less a margin for encoding) passes. Cached meshes are still drawn. The response then has `timings.partial` (and `deferredChunks` when far chunks were not read, `raster.sectionsDeferred` for sections not meshed); the next shot from the same place reads and meshes the rest.

A zip package is loaded lazily: a shot reads only the chunks within its render distance of the eye (plus one ring for light, culling and tint blending), found through the region headers, and a later camera reads the chunks it lacks into the same cached scene. A scene that would grow past 2,400 chunks is reloaded around the new camera instead, so memory stays bounded on large maps. Incremental reloads check only the chunks a scene holds. `MC_RENDER_LAZY=0` loads whole packages. Directories always load whole.

### Worker camera and control options

- `camera.timeOfDay`: Minecraft day ticks (wraps modulo `24000`). Sets sky color, sun/moon/stars, and sky-light level; block light stays unchanged so torches and lamps stand out at night. `nightVision` lifts dark areas to the daytime floor. Without `timeOfDay`, the shot keeps the daytime sky without a sun (`weather` alone defaults to noon).
- `camera.weather`: `clear` (default), `rain`, or `thunder`. Darkens sky light, greys sky/fog/clouds, and hides sun/moon (no rain particles).
- `camera.raster`: `true` draws a software raster from per-section meshes (16³ blocks) cached across shots of the same scene and lighting: light sampled at face corners and interpolated (smooth lighting), no supersampling, frames up to 3840×2160. Fluids, triangle (OBJ) models and fallback cubes are meshed too; only scenes with over 2,000,000 display faces fall back to ray tracing (capped at 1920×1080). As in the 1.21.1 client, terrain is drawn within a cylinder of `camera.viewDistance` chunks around the eye (2–32, default 12: 192 blocks horizontally and vertically) and fades into the fog over the last tenth of it (4 to 64 blocks, smoothstep), in both modes; nothing beyond is drawn. The fog colour and the sky follow the render distance as in the client: the horizon fog takes on the sky colour at short distances (`FogRenderer.setupColor`), the sky disc 16 blocks above the eye fades into it over the render distance, and the dark void disc shows only below y 63. A camera outside the map adds its horizontal distance to the map to the radius and its vertical distance to the height. Sections are drawn as they are meshed: the cache keeps at most `MC_RENDER_MESH_BYTES` (default 96 MiB) of meshes, nearest first, and sections beyond it are drawn and dropped, so a frame's mesh memory stays within the budget plus one section; a larger budget makes repeated views of big maps cheaper. Response includes `renderer` (`"raster"` or `"ray"`).
- `camera.panorama`: `true` renders an equirectangular 360° × 180° sphere (even width 64–3840, height = width / 2; center faces requested yaw at horizon; defaults to cached raster unless `raster: false`). Response sets `projection: "equirectangular"` and omits the perspective ray basis.
- `camera.avoidSolid`: searches up to 384 cells upward for air while preserving fractional eye height and angles; reports `cameraBlock` and `adjustedFrom` when moved.
- `camera.displayCullDistance`: minimum display visibility distance in blocks (`0–256`; `0` keeps the entity's own range).
- `camera.format`: `"webp"` (returns `webpBase64`) or `"png"` (returns `pngBase64`, default for legacy clients). Standalone `mc-render encode-webp [quality]` also converts an RGB/RGBA PNG on `stdin` to WebP on `stdout` without loading a world.
- Memory trimming: send `{"id":"...","trim":true}` when idle to free cached terrain meshes and return unused heap to the OS while keeping loaded scenes.

### Warnings and diagnostics

- Successful responses may include `warnings` (unreadable chunks/sections or unknown chunk `DataVersion`) and `entityWarnings` (skipped entities, missing painting textures, `displayLimitExceeded`, `overlayLayersDropped` beyond the nearest 8 see-through text layers per ray sample, `ignoredCustomModelData`, `unsupportedItemComponents`).
- If loading fails with no renderable terrain, the response returns `{"id":"...","ok":false,"error":"..."}`.

## Loose cloth and the light of the game

A cube of a Bedrock model with `"sway": "<name>"` is loose cloth: it hangs from its `pivot`, the seam, and bends in the wind the way Blockfield's `UniformCloth` bends it. The geometry says next to `bones` how each kind swings:

```json
"sways": {"tail": {"lift": 150, "side": 65, "breeze": 5, "flutter": 24, "step": 1.2}}
```

- `lift` and `side` are the degrees by which cloth may swing away from the body and along it. It nears `lift` softly and never passes it.
- `breeze` and `flutter` are the waves of the free end in degrees, in still air and on a run.
- `step` is the longest straight piece in pixels; a part is cut into as many as it needs.
- `"springy": true` leans against the motion instead of hanging, as an aerial does. `"whole": true` lets all parts of the kind wave as one sheet.

A frame of a `preview-person` scene takes the air as `"wind": {"near": [0, -1, 0], "far": [0, -1, 0], "strength": 0, "seconds": 2.5}`: unit vectors of the pull at the seam and at the free end in the axes of the scene, how strong the wind is from 0 to 1, and the time for the waves. Without `wind` the cloth hangs as it is sewn.

`"held": {"gun": {...}}` takes `"attachments"`, a list of what the gun wears, each written like `--attach` of `preview-weapon`: `"scope_pos=scope.geo.json:scope.png:display=scope_display.json"`.

`preview-weapon --view firstperson --aim <track.json>` is for a clip that already brings the gun to the eye. The track, `[[seconds, raised, fov], ...]`, tells how far the sights are raised (from 0 to 1) and the vertical field of view at that moment. A sight or scope given with `--attach` and its display file then shows its mark and opens its lens as it does in the game.

`"light": "game"` in the scene lights players with the two lamps of the 1.21.1 overworld, which stand still while the camera turns. `"studio"`, the default, moves with the camera.

## Flicker of faces that lie too close

The previews keep exact depth, so two faces a hair apart always draw cleanly, while the game rounds depth and lets them show through each other. `"game_depth": {}` in a `preview-person` scene draws with the depth buffer of the 1.21.1 client instead (`"view_distance"` in chunks, 12 by default, moves its far plane).

`check-flicker` finds such places. It moves a camera away from the model in 16 steps of 0.013 blocks, from four sides, as a player sees it on a 1080p screen (4, 20, 40 and 80 blocks away) and through an 8x sight (40 and 80 blocks):

```bash
mc-render check-flicker --scene people.json --out marks.png --max-flicker 5 --max-scope-flicker 60
mc-render check-flicker --geo truck.geo.json --texture truck.png
mc-render check-flicker --item blockfield:drone --assets-dir mod/client/src/main/resources
```

- `eye` and `scope` are the largest numbers of pixels that change between two surfaces at one step, without and through the sight. The report repeats exactly for the same binary and files. Above a limit the command exits with 3 (1 is a failure, 2 a wrong command line).
- `looks` has the worst side of every tile, frame and distance, and in `pairs` the fighting cubes as `bone#place in the bone`, the most visible first. `--out` draws the same looks in grey with the flicker in red.
- Only a pixel that starts or stops to differ from a frame drawn without rounding counts, so outlines that move with the camera do not. An outline inside the model that rounding moves by one pixel is counted apart, in `edges`.
- Faces hide each other for sure when the gap in blocks is over two steps of depth, `z² / 420000` at `z` blocks: 0.015 blocks at 80, 0.004 at 40. The face drawn later wins a tie.

What the game does, from its code: near plane 0.05, far plane four render distances, `LEQUAL`, the main buffer turned into `DEPTH32F_STENCIL8` by TaCZ (as fine as 24 bits beyond 0.1 blocks), `VIEW_OFFSET_Z_LAYERING` on armour and wearables, and wearables drawn in the order of Blockfield's `UniformModel`. What is assumed: the video card interpolates depth without an error of its own; the shin is drawn before the knee pad (Java shuffles the two at every start of the client); quads too small to show are drawn, though the client skips them. Shader packs and blocks as the world draws them are not covered; a block is checked as its item.

## Traced light on a video card

`mc-render-gpu` is a separate binary for promotional stills: the same worlds and people as above, lit by path tracing with a sun, bounced light, glowing blocks, haze, water and glass. It needs a Vulkan driver with `VK_KHR_ray_query`; the ordinary `mc-render` does not change and needs no video card.

```bash
cargo install --locked --features gpu --bin mc-render-gpu --git https://github.com/Blockfield/mc-render.git
mc-render-gpu --check
mc-render-gpu --shot shot.json --assets render-assets.zip --out still.png --draft
```

```json
{
  "world": "world.zip",
  "radius": 160,
  "camera": { "x": 60.5, "y": 72.6, "z": 1.5, "yaw": 82, "pitch": 2, "fov": 60, "width": 1920, "height": 1080 },
  "light": { "sun": [250, 24], "haze": 0.001, "exposure": 0 },
  "actors": [{ "at": [55, 71, 2], "yaw": 262, "person": {
    "skin": "steve.png",
    "frames": [{
      "body": [0, 0, 0, 0, 0, 0],
      "parts": [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [-5, 2, 0, 0, 0, 0, 0], [5, 2, 0, 0, 0, 0, 0], [-1.9, 12, 0, 0, 0, 0, 0], [1.9, 12, 0, 0, 0, 0, 0]]
    }]
  } }]
}
```

`sun` is the yaw it is seen at and its height in degrees. `weather` (`{"clouds": 0.95, "rain": 0.8, "snow": 0, "wet": 0.9, "white": 0, "dark": 0, "wind": [3, 1.5]}`, all 0 without it) covers the sky with soft clouds instead of the blocky ones, lets rain or snow fall, makes puddles that mirror the world or snow on faces with nothing above them, darkens the sky for a storm, and moves grass, flowers and crowns of trees near the camera; `wind` is blocks a second towards x and z, and a strong one carries leaves. `strikes` (`[{"second": 1.2, "at": [10, 64, -80], "power": 0.8}]`) are lightnings: the second of the clip, where they meet the ground and how brightly they light the sky. `shaders` (`{"relief": 0.7, "shine": 0.5, "contact": 0.6, "shafts": 0.7, "lens": 0.012, "flare": 1, "adapt": 0, "soft": 1.8}`, all 0 without it but `soft`, which is 0.8) are effects that need the scene: relief of surfaces from their textures, reflections in metal, polished stone, tiles and wood, darkness where things meet, shafts of the sun, a lens that blurs what is out of focus (its opening in blocks), streaks of light through fire and lamps, exposure that follows the picture as an eye does, and the radius of the sun in degrees, which makes shadows crisp or soft. `focus` in a key of `flight` says how many blocks ahead the lens is sharp; without it everything is. `filters` (`[{"second": 0, "saturation": 1}, {"second": 2, "saturation": 0, "contrast": 0.4}]`) only change the colours of the finished picture and go smoothly from one second of the clip to the next: `exposure`, `contrast`, `saturation`, `warmth`, `split` (blue shadows, yellow lights), `glow`, `corners` and `grain`. `person` is a tile of a `preview-person` scene, and `--frame` picks its pose. `--draft` takes 8 samples per pixel, the default is 256, and `--samples` sets any other number. `--shot` also reads the packed shots of `--queue`. `--seed` draws the same picture with other noise: the light of two seeds differs only by the error of each, which tells how far a picture is from the truth.

`--frames 0..300 --out <folder>` draws a clip and leaves out frames that are already there, so an interrupted one goes on where it stopped. `flight` moves the camera smoothly through keys; `fps` is 60 by default:

```json
"flight": [
  { "second": 0, "x": 60.5, "y": 72.6, "z": 1.5, "yaw": 82, "pitch": 2, "fov": 60 },
  { "second": 5, "x": 48, "y": 74, "z": 6, "yaw": 120, "pitch": 8, "fov": 50 }
]
```

`props` are models that fly on their own, and `effects` hold what hangs in the air. Both list every frame of the clip, as do the `frames` of a person:

```json
"props": [{ "model": { "gun": { "geo": "rocket.json", "texture": "rocket.png", "scale": 1 } }, "frames": [[60, 73, 2, 262, 0, 0], null] }],
"effects": {
  "textures": ["smoke.png", "stone.png"],
  "frames": [{
    "sprites": [{ "texture": 0, "at": [60, 73, 2], "size": [0.5, 0.5], "turn": 0.3, "color": [1, 0.6, 0.2], "opacity": 0.8, "glow": 2 }],
    "chunks": [{ "texture": 1, "at": [58, 74, 2], "size": [0.4, 0.4, 0.4], "turn": [0, 1, 0, 0.5], "piece": [0, 0, 1] }],
    "flashes": [{ "at": [60, 73, 2], "color": [10, 6, 3] }]
  }]
}
```

A prop is placed by x, y, z, yaw, pitch and roll. Sprites face the camera and scatter light like small clouds; `along` lays one along a direction, as a spark. Chunks are boxes cut out of a texture, and flashes light the scene for one frame. A chunk that lies still, such as a stain, is named once in `stays` next to `frames`: `{ "from": 12, "chunk": { … } }` keeps it from the thirteenth entry of `frames` to the end.

`"broken": [{ "from": 12, "blocks": [[60, 72, 2]] }]` takes blocks out of the world from the thirteenth entry on, as a blast does; `"from": 0` leaves them out of the whole clip.

`"shutter": { "open": 0.5, "moments": 8 }` smears what moves: a frame is put together from that many moments, spread over the part of the frame that the shutter stays open. People, props and effects then list every moment, eight for each frame here.

`--denoiser <libOpenImageDenoise.so>` cleans noise with [Open Image Denoise](https://www.openimagedenoise.org) 2 instead of the filter built in, which keeps more detail. With `--draft` it works in its fast mode, and `--denoiser-quality` sets any other. It runs on the video card when the library has a part for it, which `--denoiser-device` can demand or forbid. Colours and normals are cleaned before the light; `--guides noisy` leaves that out, which takes about a third of the time and blurs a little more. `--guides traced` does not clean them either, but averages them over a few more rays through each pixel that stop at the first surface: with a few samples per pixel it is both faster and sharper than cleaning. `--looks` sets how many such rays, 3 by default.

`--queue a.json,b.zst --encoder <program> --out <folder>` draws many clips with one card and one denoiser, each as soon as its file is there. A `.zst` is a shot whose sprites and chunks are columns of whole numbers, as `src/packed.rs` describes. Frames never become pictures on the disk: the card develops them, brings them to the size of `--video` and turns them into NV12, and the program, started as `<program> <name> <width> <height> <frames> <file>`, reads them from its input. The clips of a queue share the world and its meshes, and `--world <folder>` loads it before the first file comes. When Vulkan and the denoiser run on the same NVIDIA card, frames go between them without a copy through the processor. The output says `clip <name> <frames> <seconds> s <size> bytes` for every finished one and what each stage took.

`--queue … --raster` draws the same clips many times faster, for looking at movement, cameras and cuts. Rays only bake the light that stands still: probes on a lattice around the camera keep what comes to them from six sides. Clips of one place share that light, and `--light <folder>` keeps it for the next runs, up to 1 GiB; after a change of the world, the sun or the program it is baked anew, and blocks that a clip breaks change it only near them. Frames are then drawn as triangles, with the sun through maps of shadows. Glass, water and smoke are mixed from far to near. It needs no denoiser. What differs from traced light: flashes shine through walls, blocks that break during the clip are missing from the baked light from its start, reflections show only the mean light around, and of the moments of a shutter only the first is drawn.

`--barrels` prints where the gun of every actor ends and points in each frame, as if they stood at zero and faced north, so that shots can start at the muzzle.

Not drawn yet: the second magazine of a reload, tints of display entities, and light from invisible `minecraft:light` blocks.

## License

[MIT](LICENSE)
