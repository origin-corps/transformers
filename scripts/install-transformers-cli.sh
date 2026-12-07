#!/usr/bin/env sh
# install-transformers-cli.sh — install Transformers-Fusion CLI/TUI + aliases to PATH.
# No commit/push/merge. NOT llama.cpp. NOT Inferno. Honest no-fake.
set -eu
REPO="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO/.ztmp/cli-adapters-test}"
PREFIX="${PREFIX:-$HOME/.local}"
[ "${1:-}" = "--system" ] && PREFIX="/usr/local"
mkdir -p "$PREFIX/bin"
if [ "${NO_BUILD:-0}" != "1" ]; then cmake --build "$BUILD_DIR" --target transformers-cli transformers-tui; fi
CLI="$BUILD_DIR/transformers-cli"; TUI="$BUILD_DIR/transformers-tui"
[ -x "$CLI" ] || { echo "transformers-cli not built at $CLI" >&2; exit 1; }
cp "$CLI" "$PREFIX/bin/transformers-cli"; cp "$CLI" "$PREFIX/bin/transformers"; cp "$CLI" "$PREFIX/bin/tf"; cp "$CLI" "$PREFIX/bin/transformers-fusion-cli"
[ -x "$TUI" ] && cp "$TUI" "$PREFIX/bin/transformers-tui" || true
echo "Add to PATH: export PATH=\"$PREFIX/bin:\$PATH\""
echo "Aliases: transformers-cli transformers tf transformers-fusion-cli transformers-tui"
echo "Run: transformers-cli ; transformers-cli --help ; transformers-cli --version ; transformers-cli formats ; transformers-tui"
echo "Convert 1.75: transformers-cli convert in.gguf out.quant --format Q_1_K_H  (LOSSY; streaming; NOT FP32 108GB)"
echo "imatrix: my repo has NO imatrix; converters re-quantize WITHOUT imatrix; Q2_0->1.75 NOT imatrix-quality."
echo "NOT llama.cpp; NOT Inferno; NOT claim model-run/CUDA; NOT commit/push/merge."
