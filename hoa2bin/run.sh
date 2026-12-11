#!/usr/bin/env bash
# Run the Treble10 HOA8 -> binaural HYBRID decoder.
#   ./run.sh                 # full run on GPU0, paths from conf.py
#   GPU=1 ./run.sh           # pick GPU
#   TREBLE_LIMIT=2 ROT_STRIDE=30 ./run.sh   # quick spot-check
cd "$(dirname "$0")"
PY="${PY:-python}"   # needs pyarrow+soundfile+torch+scipy+h5py
OB="$($PY -c 'import conf; print(conf.OPENBLAS_DIR)')"     # SAF .so links openblas
GPU="${GPU:-0}"
CUDA_VISIBLE_DEVICES="$GPU" LD_LIBRARY_PATH="$OB" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PY" generate_hybrid.py "$@"
