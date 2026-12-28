#!/usr/bin/env bash
set -euo pipefail
if [[ $# == 0 ]]; then set -- --duration 5; fi
if [[ $# != 2 || $1 != --duration || ! $2 =~ ^(5|10|15)$ ]]; then
  echo 'Usage: run_e2e.sh [--duration 5|10|15]' >&2
  exit 2
fi
exec bash "$(dirname "$0")/benchmark.sh" --durations "$2" --repeats 1
