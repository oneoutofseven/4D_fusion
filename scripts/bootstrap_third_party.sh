#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="$ROOT/third_party"

# shellcheck source=/dev/null
source "$THIRD_PARTY/versions.env"

ensure_checkout() {
    local name="$1"
    local url="$2"
    local commit="$3"
    local directory="$4"

    if ! git -C "$directory" rev-parse --git-dir >/dev/null 2>&1; then
        echo "[bootstrap] Cloning $name"
        git clone "$url" "$directory"
    fi

    local current
    current="$(git -C "$directory" rev-parse HEAD)"
    if [[ "$current" != "$commit" ]]; then
        if [[ -n "$(git -C "$directory" status --porcelain)" ]]; then
            echo "[bootstrap] $name has local changes at the wrong revision." >&2
            echo "[bootstrap] Refusing to overwrite: $directory" >&2
            exit 1
        fi
        git -C "$directory" fetch origin "$commit"
        git -C "$directory" checkout --detach "$commit"
    fi
}

apply_once() {
    local name="$1"
    local directory="$2"
    local patch_file="$3"

    if git -C "$directory" apply --check "$patch_file" >/dev/null 2>&1; then
        echo "[bootstrap] Applying $name integration patch"
        git -C "$directory" apply "$patch_file"
    elif git -C "$directory" apply --reverse --check "$patch_file" >/dev/null 2>&1; then
        echo "[bootstrap] $name integration patch already applied"
    else
        echo "[bootstrap] Cannot apply or recognize patch: $patch_file" >&2
        exit 1
    fi
}

mkdir -p "$THIRD_PARTY"

if git -C "$ROOT" rev-parse --show-toplevel >/dev/null 2>&1; then
    echo "[bootstrap] Initializing pinned outer submodules"
    git -C "$ROOT" submodule update --init \
        third_party/MonoFusion third_party/EgoMono4D
fi

ensure_checkout MonoFusion "$MONOFUSION_URL" "$MONOFUSION_COMMIT" \
    "$THIRD_PARTY/MonoFusion"
ensure_checkout EgoMono4D "$EGOMONO4D_URL" "$EGOMONO4D_COMMIT" \
    "$THIRD_PARTY/EgoMono4D"

echo "[bootstrap] Initializing MonoFusion top-level submodules"
# The pipeline does not need the large development-only submodules nested
# inside xFormers/flash-attention, so avoid a recursive checkout here.
git -C "$THIRD_PARTY/MonoFusion" submodule update --init

mkdir -p "$THIRD_PARTY/EgoMono4D/dependencies"
ensure_checkout UniDepth "$UNIDEPTH_URL" "$UNIDEPTH_COMMIT" \
    "$THIRD_PARTY/EgoMono4D/dependencies/UniDepth"
ensure_checkout CoTracker "$COTRACKER_URL" "$COTRACKER_COMMIT" \
    "$THIRD_PARTY/EgoMono4D/dependencies/co-tracker"

apply_once MonoFusion "$THIRD_PARTY/MonoFusion" \
    "$ROOT/patches/monofusion.patch"
apply_once EgoMono4D "$THIRD_PARTY/EgoMono4D" \
    "$ROOT/patches/egomono4d.patch"
apply_once UniDepth "$THIRD_PARTY/EgoMono4D/dependencies/UniDepth" \
    "$ROOT/patches/unidepth.patch"

echo "[bootstrap] Third-party source is ready. Data, weights, and Conda environments are separate."
