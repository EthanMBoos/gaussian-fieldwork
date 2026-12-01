#!/usr/bin/env bash
# Source this file to configure Isaac Sim's scratch-backed storage.
# Keep project code separate from the sibling Isaac Sim runtime directory.
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export ISAAC_ROOT="${ISAAC_ROOT:-$(dirname -- "$PROJECT_ROOT")/isaacsim}"
export DATASET_ROOT="${DATASET_ROOT:-$(dirname -- "$PROJECT_ROOT")/datasets}"
export ISAAC_IMAGE="${ISAAC_IMAGE:-$ISAAC_ROOT/images/isaac-sim-6.1.0.sif}"
export APPTAINER_CACHEDIR="$ISAAC_ROOT/apptainer-cache"
export APPTAINER_TMPDIR="$ISAAC_ROOT/tmp"
export TMPDIR="$ISAAC_ROOT/tmp"
