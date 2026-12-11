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

Only on this branch: `VICTORY_VK_DRIVER` in `run.conf` (pick another RADV build) and
`tools/directmesh-mesa.sh` (an optional driver, see [below](#barycentrics-from-the-driver-instead-directmesh)).

## Install

Same as upstream (see the README), from this fork and branch. The one-line installer
(clone + Xmemlauncher):

```sh
curl -fsSL https://raw.githubusercontent.com/buccanr/VIctory-xmem-RDNA1/rdna1/install.sh | XMEM_REPO_URL=https://github.com/buccanr/VIctory-xmem-RDNA1.git XMEM_BRANCH=rdna1 bash
```

Or by hand:

```sh
git clone -b rdna1 https://github.com/buccanr/VIctory-xmem-RDNA1.git VIctory-xmem
cd VIctory-xmem
./install-launcher.sh          # or, without the launcher: ./setup.sh, then ./build.sh
```

Then add these lines to `run.conf` (all four RDNA 1 switches are off by default),
before the first start:

```sh
CONSOLE=series-s
VICTORY_BVH_BUILDER=0
VICTORY_MESH_EXPANSION=1
VICTORY_PASSED_BARY=1
VICTORY_BARY_FLAT=1
VICTORY_SKIP_PIPELINES=f22a76fcb967ee59
```

- `CONSOLE=series-s`: 8 GB cards are tight on video memory; the Series S profile
  uses less.
- `VICTORY_BVH_BUILDER=0`: no ray tracing (RDNA 1 has none).
- `VICTORY_SKIP_PIPELINES`: `f22a76fcb967ee59` is a global-illumination probe
  pass that draws dark slabs over the Series S scene.
  Earlier versions of this page also skipped `24abbd85477b8da6`, a screen-tile
  pass that hung an RX 5700 on an older build. It draws the water, so skipping it
  leaves the sea see-through with black blocks at the horizon. It no longer hangs
  on this branch, so remove it from your `run.conf` if you added it.

Play with Xmemlauncher's Play button, or in a terminal from the checkout:

```sh
./run.sh play
```

The first start translates every shader again (the switches change the shader
cache key): expect several minutes with no window before the game shows
(`tail -f local/run/last.log` shows the progress).

## What to expect

Measured on an RX 5700 (8 GB) with a Ryzen 7 3700X, this branch, 2026-12-09:

- Intro and prologue play with no GPU reset and no error in the log; on an earlier
  base (2026-12-07) the big open-world flashback played too.
- Since 2026-12-10, expanded mesh draws are batched (`VICTORY_MESH_WINDOW`, on by
  default). Measured the same way: the crowded hall 20.4 FPS (GPU 49 ms, was about
  9.5 FPS / 105 ms), the cell 21.2 FPS, the corridor 30.3 FPS. The open-world
  flashback (robbery, rooftop chase) 17.2 FPS median, 14.7 lowest (was about 5).
  If something draws wrong, try `VICTORY_MESH_WINDOW=1` in `run.conf` (no batching)
  and tell us whether it goes away.
- Before batching (2026-12-09): prison interiors 7-24 FPS, about 10 FPS in a typical
  scene (GPU busy ~100%, video memory ~90% used). Open world about 5 FPS (2026-12-07).
- Faces, characters, glass and lighting draw correctly.
- Known glitches: textures arriving late (black or blurry for a moment), a few
  rainbow-noise textures, white specks on character edges.
- Reboot after any GPU reset before playing again: a reset card has crashed the
  desktop on the next run.

## Barycentrics from the driver instead (DirectMesh)

[DirectMesh](https://github.com/lonewolf0622/Mesh-Shaders-for-Rdna-1-) is a patched
RADV that adds driver barycentrics (and mesh shaders) on RDNA 1. xmem needs its own
patched Mesa, so DirectMesh cannot be loaded as is; `tools/directmesh-mesa.sh` ports
its barycentric part (not the mesh shaders) onto xmem's Mesa and builds it as a
second driver next to the normal one:

```sh
./setup.sh mesa                  # if not done yet: the normal patched Mesa
./tools/directmesh-mesa.sh       # several minutes; writes deps/mesa-dm-inst
```

Then in `run.conf`, in place of `VICTORY_PASSED_BARY=1` and `VICTORY_BARY_FLAT=1`:

```sh
VICTORY_VK_DRIVER=/path/to/VIctory-xmem/deps/mesa-dm-inst/share/vulkan/icd.d/radeon_icd.x86_64.json
VICTORY_PASSED_BARY=0
VICTORY_BARY_FLAT=0
```

(the script prints the exact path). Remove those lines to go back. The first start
translates the shaders again.

Compared on the same save and scenes (RX 5700, 2026-12-09):

| | `VICTORY_PASSED_BARY=1` (stock driver) | DirectMesh driver |
|---|---|---|
| Errors, GPU resets | none | none |
| Pipelines refused by the host | 44 | 44 |
| Typical scene, FPS median | 10.4 | 11.5 |
| Crowded hall (same spot) | 9.5 FPS, 105 ms GPU | 9.4 FPS, 107 ms GPU |
| Picture | correct | identical |

Both work and the speed difference is within scene noise, so `VICTORY_PASSED_BARY=1`
stays the recommended setting: it needs no second driver. The DirectMesh driver is
there to compare, or if the passed barycentrics misbehave somewhere.

## Reporting

Please open issues on this fork, not upstream, for anything RDNA 1 specific. Include
your card, `run.conf` (without `GAME`), which driver you used, and the log from
`local/run/`.
