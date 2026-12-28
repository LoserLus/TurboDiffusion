#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
docker build --network none -t "${IMAGE:-local/turbodiffusion:bw1000-gfx936}" "$@" .
