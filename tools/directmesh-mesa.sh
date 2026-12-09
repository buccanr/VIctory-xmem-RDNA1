#!/usr/bin/env bash
# Builds a second RADV with DirectMesh's barycentrics for RDNA 1 (RX 5000), next to
# the one setup.sh builds. Optional: the rdna1 branch's VICTORY_PASSED_BARY=1 does
# the same job without a driver change. See RDNA1.md.
#
# Port of the barycentric part of DirectMesh (lonewolf0622/Mesh-Shaders-for-Rdna-1-,
# GFX10.1 vertex-order recovery) onto xmem's Mesa 26.3.1; its mesh shader part is
# left out. The patch is not in patches/, because setup.sh applies every
# patches/mesa.*.patch to the stock driver too.
#
# Needs ./setup.sh mesa first (deps/mesa with xmem's patch). Writes deps/mesa-dm
# (source copy) and deps/mesa-dm-inst; deps/mesa and deps/mesa-inst stay as they are.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
deps=$root/deps src=$deps/mesa dm=$deps/mesa-dm patch=$root/tools/directmesh-mesa.patch
log=$deps/mesa-dm.log

if [ ! -f "$src/meson.build" ] || [ ! -d "$deps/mesa-inst" ]; then
  echo "run ./setup.sh mesa first: this starts from its patched Mesa"; exit 1
fi

echo "copying deps/mesa"
# Only the top-level build folder is left out: Mesa tracks other folders named build.
rsync -a --delete --exclude /build "$src/" "$dm/"
if ! git -C "$dm" apply --check "$patch" 2>/dev/null; then
  echo "tools/directmesh-mesa.patch does not apply to this Mesa (patches/mesa.patch changed?)"; exit 1
fi
git -C "$dm" apply "$patch"

# Its own pipeline cache key, so its pipelines never mix with the stock driver's;
# it changes with either patch.
id=$( { git -C "$src" diff HEAD; cat "$patch"; } | sha1sum | cut -c1-40)

b=$dm/build
: >"$log"
if [ ! -f "$b/build.ninja" ]; then
  meson setup "$b" "$dm" --prefix "$deps/mesa-dm-inst" --buildtype release -Db_ndebug=true \
    -Dvulkan-drivers=amd -Dgallium-drivers= -Dplatforms=x11,wayland -Dllvm=disabled \
    -Dgles1=disabled -Dgles2=disabled -Dopengl=false -Dgbm=disabled -Dglx=disabled -Degl=disabled \
    -Dvideo-codecs= -Dvulkan-layers= -Dtools= >>"$log" 2>&1 || { tail -n 30 "$log"; exit 1; }
fi
meson configure "$b" -Dradv-build-id="$id" >>"$log" 2>&1 || { tail -n 30 "$log"; exit 1; }
echo "building (several minutes; log: deps/mesa-dm.log)"
meson install -C "$b" >>"$log" 2>&1 || { tail -n 30 "$log"; exit 1; }

icd=$deps/mesa-dm-inst/share/vulkan/icd.d/radeon_icd.x86_64.json
echo
echo "built. To play with it, put these lines in run.conf (remove them to go back):"
echo "  VICTORY_VK_DRIVER=$icd"
echo "  VICTORY_PASSED_BARY=0"
echo "  VICTORY_BARY_FLAT=0"
