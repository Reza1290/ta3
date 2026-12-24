#!/usr/bin/env bash
set -e

WS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "============================================================"
echo "TA3 Portable Workspace Setup (Linux / macOS)"
echo "Root: $WS_ROOT"
echo "============================================================"

if [ -f "$WS_ROOT/.gitmodules" ]; then
    echo "[1/3] Initializing Git Submodules..."
    git -C "$WS_ROOT" submodule update --init --recursive
fi

mkdir -p "$WS_ROOT/data" "$WS_ROOT/weights"

link_dir() {
    local target="$1"
    local link_path="$2"
    if [ -L "$link_path" ] || [ -e "$link_path" ]; then
        echo "[OK] Already exists: $link_path"
    else
        ln -s "$target" "$link_path"
        echo "[+] Linked: $link_path -> $target"
    fi
}

echo "[2/3] Linking shared data and weights..."
if [ -d "$WS_ROOT/projects/m3-m2-experiments" ]; then
    link_dir "$WS_ROOT/data" "$WS_ROOT/projects/m3-m2-experiments/data"
    link_dir "$WS_ROOT/weights" "$WS_ROOT/projects/m3-m2-experiments/weights"
fi

if [ -d "$WS_ROOT/projects/m3-m2-cdss-app" ]; then
    link_dir "$WS_ROOT/data" "$WS_ROOT/projects/m3-m2-cdss-app/data"
    link_dir "$WS_ROOT/weights" "$WS_ROOT/projects/m3-m2-cdss-app/weights"
    if [ -d "$WS_ROOT/projects/m3-m2-experiments/src" ]; then
        link_dir "$WS_ROOT/projects/m3-m2-experiments/src" "$WS_ROOT/projects/m3-m2-cdss-app/src"
    fi
fi

echo "[3/3] Checking 2D crops..."
if [ -d "$WS_ROOT/data/processed/crops_2d" ]; then
    COUNT=$(find "$WS_ROOT/data/processed/crops_2d" -maxdepth 1 -name "*.npy" | wc -l)
    echo "[OK] Found $COUNT 2D crop files ready for training!"
else
    echo "[!] data/processed/crops_2d not found."
fi

echo "Setup complete! Next: cd projects/m3-m2-experiments && pytest tests -v"
