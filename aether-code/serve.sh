#!/usr/bin/env bash
# Starts the Aether Code model server (llama.cpp plus the proxy) from the model bundle.
# Run it in its own terminal, then start the chat with: cargo run --release
#   ./serve.sh          the 16-bit model (best answers, about 1 GB of memory)
#   ./serve.sh small    the 4-bit model (smaller and faster, a little less exact)
# AETHER_BUNDLE points at the bundle folder if it is not in the default place.
set -euo pipefail
BUNDLE="${AETHER_BUNDLE:-$HOME/code/millelith/ai/dist/aether-code-bundle}"
[[ -x "$BUNDLE/start.sh" ]] || { echo "no model bundle at $BUNDLE (set AETHER_BUNDLE)" >&2; exit 1; }
exec "$BUNDLE/start.sh" "$@"
