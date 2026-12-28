#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
h3=turbodiffusion/h3
pv=${PV_DIR:-/opt/bw1000/pv}
(cd "$pv" && sha256sum -c -) < docker/bw1000/pv.sha256
while read -r hash lib; do
  install -m 755 "$pv/$lib" "$h3/request/$lib"
done < docker/bw1000/pv.sha256
bash tools/build_bw1000_attention.sh "$PWD/$h3/sparse"
bash "$h3/port_bw1000/build_all.sh"
