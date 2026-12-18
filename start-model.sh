#!/bin/sh
# Cache the exact quantization used for the live demo outside the submission.
set -eu
command -v llama-server >/dev/null || { echo "Install llama.cpp and make llama-server available on PATH." >&2; exit 1; }
cache_dir="${XDG_CACHE_HOME:-$HOME/.cache}/langgraph-research-assistant"
model="$cache_dir/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
mkdir -p "$cache_dir"
if [ ! -f "$model" ]; then
    download=$(mktemp "$cache_dir/download.XXXXXXXX")
    trap 'rm -f "$download"' EXIT
    url='https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
    curl --fail --location --retry 2 --output "$download" "$url"
    python3 - "$download" <<'PY'
import hashlib
import sys

with open(sys.argv[1], "rb") as file:
    digest = hashlib.file_digest(file, "sha256").hexdigest()
if digest != "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597":
    sys.exit("Incomplete or unexpected model download. Run the launcher again.")
PY
    mv "$download" "$model"
fi
exec llama-server -m "$model" --alias research-local --host 127.0.0.1 --port 18423 -c 8192 -np 1
