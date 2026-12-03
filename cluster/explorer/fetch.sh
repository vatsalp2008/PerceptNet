#!/bin/bash
# Copy results from the cluster into ./outputs: the JSON / Markdown files the evaluation
# scripts write and the figures (no checkpoints, engines or raw tracker output).
# Usage: cluster/explorer/fetch.sh [host] [repo dir on the cluster]
set -euo pipefail
HOST=${1:-explorer-xfer}
SRC=${2:-perceptnet}
cd "$(dirname "$0")/../.."
mkdir -p outputs
rsync -az --prune-empty-dirs --include '*/' --include '*.json' --include '*.md' --include '*.png' \
    --exclude '*' "$HOST:$SRC/outputs/" outputs/
echo "fetched $HOST:$SRC/outputs -> outputs/"
