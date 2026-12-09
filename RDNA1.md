# VIctory xmem on RDNA 1 (RX 5000 series)

This branch (`rdna1`) is upstream VIctory xmem plus four changes that let it run on
RDNA 1 cards (RX 5500, 5600, 5700), which upstream does not support. Each change is
also an upstream pull request on its own; this branch puts them together so you
can try them without merging anything yourself.

| Change | What it does | Upstream |
|---|---|---|
| Pipeline save race | A pipeline whose cache file another thread is writing is kept instead of refused | #782 |
| Release-build pipeline skip | `VICTORY_SKIP_PIPELINES` works in normal (release) builds, so a pass that hangs the GPU can be left out | #783 |
| Passed barycentrics | RDNA 1's driver gives pixel shaders no barycentrics; a geometry stage passes them instead of the pipeline being refused | PR 3 |
| Mesh expansion | RDNA 1 has no mesh shaders; each mesh draw runs as a compute pass plus a plain draw instead of being dropped (most of the scene) | PR 4 |

## Install

Same as upstream (see the README: `setup.sh`, `build.sh`, the launcher), from this
branch:

```sh
git clone -b rdna1 https://github.com/buccanr/VIctory-xmem-RDNA1.git
```

Then add these lines to `run.conf` (all four RDNA 1 switches are off by default):

```sh
CONSOLE=series-s
VICTORY_BVH_BUILDER=0
VICTORY_MESH_EXPANSION=1
VICTORY_PASSED_BARY=1
VICTORY_BARY_FLAT=1
VICTORY_SKIP_PIPELINES=24abbd85477b8da6,f22a76fcb967ee59
```

- `CONSOLE=series-s`: 8 GB cards are tight on video memory; the Series S profile
  uses less.
- `VICTORY_BVH_BUILDER=0`: no ray tracing (RDNA 1 has none).
- `VICTORY_SKIP_PIPELINES`: `24abbd85477b8da6` is a screen-tile pass that hangs an
  RX 5700 when the intro switches to gameplay; `f22a76fcb967ee59` is a
  global-illumination probe pass that draws dark slabs over the Series S scene.
- The first start translates every shader again (the switches change the shader
  cache key): expect several minutes before the game shows.

## What to expect

Measured on an RX 5700 (8 GB) with these changes on an earlier upstream base
(2026-12-07); this branch's own figures follow once tested:

- Intro, prologue and the big open-world flashback all play, with no GPU reset.
- Interiors 6-15 FPS, open world about 5 FPS: the card is busy (~99%) and video
  memory is near full (~90%).
- Known glitches: textures arriving late (black or blurry for a moment), a few
  rainbow-noise textures, white specks on character edges.
- Reboot after any GPU reset before playing again: a reset card has crashed the
  desktop on the next run.

## Barycentrics from the driver instead (DirectMesh)

[DirectMesh](https://github.com/lonewolf0622/Mesh-Shaders-for-Rdna-1-) is a patched
RADV that adds driver barycentrics (and mesh shaders) on RDNA 1. xmem needs its own
patched Mesa, so DirectMesh cannot be loaded as is. A comparison of its barycentrics
against `VICTORY_PASSED_BARY=1` on this branch is in progress; this section will say
how to try it.

## Reporting

Please open issues on this fork, not upstream, for anything RDNA 1 specific. Include
your card, `run.conf` (without `GAME`), and the log from `local/run/`.
