#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RESIDENT_EXPORT_MODE=stream H3_PORT_ENABLE=${H3_PORT_ENABLE:-1}
if [[ ${1:-} == --help ]]; then
  echo 'benchmark.sh [--durations 5 10 15] [--repeats 3]'
  exit 0
fi
bash scripts/bw1000/check_env.sh
run=$(mktemp -d "/workspace/results/sp8-$(date +%Y%m%d-%H%M%S)-XXXXXX")
chmod 755 "$run"
echo "Output: $run/requests/results.json"
cp configs/bw1000/full_stack.yaml "$run/config.yaml"
{
  printf 'H3_PORT_ENABLE=%s RESIDENT_EXPORT_MODE=%s\n' "$H3_PORT_ENABLE" "$RESIDENT_EXPORT_MODE"
  printf 'H3_SP8_DTK_NATIVE=%s H3_SP8_REUSE_AUDIO_STREAM=%s\n' "${H3_SP8_DTK_NATIVE:-0}" "${H3_SP8_REUSE_AUDIO_STREAM:-0}"
  printf 'torchrun --standalone --nproc_per_node=8 -m turbodiffusion.h3.request.run_sp8 '
  printf '%q ' "$run/config.yaml" "$run/requests" "$@"
  echo
  torchrun --standalone --nproc_per_node=8 -m turbodiffusion.h3.request.run_sp8 \
    "$run/config.yaml" "$run/requests" "$@"
} 2>&1 | tee "$run/run.log"
python scripts/bw1000/check_results.py "$run/requests/results.json" | tee -a "$run/run.log"
