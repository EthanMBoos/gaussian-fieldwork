#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../scripts/env.sh"

if [[ -z "${SLURM_JOB_ID:-}" || "$(hostname -s)" == login* ]]; then
    printf 'Run this inside a Slurm GPU compute-node shell, not on a login node.\n' >&2
    exit 1
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && -z "${SLURM_JOB_GPUS:-}" ]]; then
    printf 'No Slurm GPU assignment is visible.\n' >&2
    exit 1
fi
command -v apptainer >/dev/null 2>&1 || { printf 'Apptainer is unavailable.\n' >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { printf 'Host Python 3 is required for experiment logging.\n' >&2; exit 1; }
[[ -r "$ISAAC_IMAGE" ]] || { printf 'Cannot read image: %s\n' "$ISAAC_IMAGE" >&2; exit 1; }

# Set up video only for route captures requesting a demo. The actual module
# loads happen in an encoder child shell, leaving the simulator environment alone.
capture_mode=preview
demo_enabled=true
expect_mode=false
for argument in "$@"; do
    if $expect_mode; then
        capture_mode="$argument"
        expect_mode=false
    else
        case "$argument" in
            --mode) expect_mode=true ;;
            --mode=*) capture_mode="${argument#--mode=}" ;;
            --no-demo) demo_enabled=false ;;
        esac
    fi
done
if [[ "$capture_mode" == route ]] && $demo_enabled; then
    source "$PROJECT_ROOT/capture/scripts/setup-video.sh"
    setup_video_encoder
fi

mkdir -p "$ISAAC_ROOT/home" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
# The SIF is read-only. RTX shader compilation and node registration require
# writable runtime caches, just as they do in the streaming launcher.
mkdir -p "$ISAAC_ROOT/kit-cache" "$ISAAC_ROOT/cache/main" "$ISAAC_ROOT/cache/computecache"
mkdir -p "$DATASET_ROOT"
# Resolve overrides before changing directories; bind mounts require host paths.
DATASET_ROOT="$(cd -- "$DATASET_ROOT" && pwd -P)"
case "$DATASET_ROOT/" in
    "$PROJECT_ROOT/"*)
        printf 'DATASET_ROOT must be outside the Git repo: %s\n' "$PROJECT_ROOT" >&2
        exit 1
        ;;
esac
printf 'Dataset directory on host: %s (container: /datasets)\n' "$DATASET_ROOT"
cd "$ISAAC_ROOT"
exec python3 "$PROJECT_ROOT/capture/warehouse/run_experiment.py" --dataset-root "$DATASET_ROOT" -- \
    apptainer exec --nv \
    --home "$ISAAC_ROOT/home" \
    --pwd /isaac-sim \
    --bind "$ISAAC_ROOT/kit-cache:/isaac-sim/kit/cache" \
    --bind "$ISAAC_ROOT/cache/main:/isaac-sim/.cache" \
    --bind "$ISAAC_ROOT/cache/computecache:/isaac-sim/.nv/ComputeCache" \
    --bind "$PROJECT_ROOT/projects:/workspace:ro" \
    --bind "$PROJECT_ROOT/capture:/capture:ro" \
    --bind "$DATASET_ROOT:/datasets" \
    --env ACCEPT_EULA=Y \
    "$ISAAC_IMAGE" /isaac-sim/python.sh /capture/warehouse/capture_warehouse.py "$@"
