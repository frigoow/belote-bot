#!/usr/bin/env bash
# Downloads the Belot networks the releases ship (belot-models-vN of this
# repository: private, so gh must be logged in, or GH_TOKEN set in CI) into
# the Android assets. app/models.sh copies them from checkpoints/ instead.
#   app/fetch_models.sh                                   # belot-models-v3
#   BELOT_MODELS_TAG=belot-models-v1 app/fetch_models.sh
set -euo pipefail
cd "$(dirname "$0")"
TAG="${BELOT_MODELS_TAG:-belot-models-v3}"
DEST=belot-app/src/main/assets/models
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
gh release download "$TAG" --repo frigoow/belote-bot --pattern belot-app-models.zip --dir "$TMP"
mkdir -p "$DEST"
ZIP="$TMP/belot-app-models.zip"
if command -v unzip >/dev/null 2>&1; then
    unzip -o -q "$ZIP" -d "$DEST"
elif command -v powershell.exe >/dev/null 2>&1; then
    ZIP_WIN="$ZIP"; DEST_WIN="$DEST"
    if command -v cygpath >/dev/null 2>&1; then
        ZIP_WIN="$(cygpath -w "$ZIP")"
        DEST_WIN="$(cygpath -w "$DEST")"
    fi
    powershell.exe -NoProfile -Command "Expand-Archive -Force -Path '$ZIP_WIN' -DestinationPath '$DEST_WIN'"
elif command -v python3 >/dev/null 2>&1; then
    python3 -m zipfile -e "$ZIP" "$DEST"
else
    tar -xf "$ZIP" -C "$DEST"
fi
echo "Models in app/$DEST:"; ls -1 "$DEST"
