#!/usr/bin/env bash
# Serve the fine-tuned PREditor with an OpenAI-compatible API.
# Usage: scripts/serve_editor.sh /path/to/merged-checkpoint [extra vllm args...]
set -euo pipefail
MODEL_DIR="${1:?usage: serve_editor.sh MODEL_DIR [extra args]}"; shift || true
PORT="${PORT:-8035}"
DP_SIZE="${DP_SIZE:-1}"
TP_SIZE="${TP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-15104}"
exec vllm serve "$MODEL_DIR" \
  --port "$PORT" --data-parallel-size "$DP_SIZE" --tensor-parallel-size "$TP_SIZE" \
  --max-model-len "$MAX_MODEL_LEN" --limit-mm-per-prompt video=1 \
  --allowed-local-media-path / --trust-remote-code "$@"
