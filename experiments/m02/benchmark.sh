#!/bin/sh
# Run the detector modes sequentially so only one process can own the webcam.
set -eu
cd "$(dirname "$0")/../.."
export MPLCONFIGDIR="$PWD/.m01/matplotlib-mediapipe"
python=.m01/mediapipe/bin/python
for mode in yolo face hand all; do
  for trial in 1 2 3; do
    printf '\nmode=%s trial=%s\n' "$mode" "$trial"
    "$python" -B experiments/m02/poc.py --mode "$mode" --warmup "${M02_WARMUP:-15}" --seconds "${M02_SECONDS:-60}" "$@"
  done
done
