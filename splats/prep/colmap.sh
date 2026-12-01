#!/usr/bin/env bash
# Recover cameras and sparse points from RGB only; never copy the source images.
set -euo pipefail

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'EOF'
Usage: bash splats/prep/colmap.sh IMAGE_DIRECTORY NEW_WORKSPACE

Run in a Slurm compute allocation with COLMAP on PATH.
The workspace must be new and outside the repository. Its images/ is a symlink.
USE_GPU=0 selects CPU feature extraction/matching; default: 1.
Uses one shared PINHOLE camera, appropriate for our fixed-intrinsics Isaac images.
EOF
    exit 0
fi
[[ $# -eq 2 ]] || { printf 'Expected IMAGE_DIRECTORY NEW_WORKSPACE; see --help.\n' >&2; exit 1; }
[[ -n "${SLURM_JOB_ID:-}" && "$(hostname -s)" != login* ]] || {
    printf 'Run COLMAP inside a Slurm compute allocation, not on a login node.\n' >&2; exit 1;
}
command -v colmap >/dev/null || { printf 'COLMAP is not on PATH; activate its environment first.\n' >&2; exit 1; }
images="$(realpath -e -- "$1")"
[[ -d "$images" ]] || { printf 'Image directory not found: %s\n' "$images" >&2; exit 1; }
workspace="$(realpath -m -- "$2")"
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
case "$workspace/" in
    "$repo/"*) printf 'Workspace must be outside the repository.\n' >&2; exit 1 ;;
esac
use_gpu="${USE_GPU:-1}"
[[ "$use_gpu" == 0 || "$use_gpu" == 1 ]] || { printf 'USE_GPU must be 0 or 1.\n' >&2; exit 1; }
if [[ "$use_gpu" == 1 && -z "${CUDA_VISIBLE_DEVICES:-}" && -z "${SLURM_JOB_GPUS:-}" ]]; then
    printf 'No Slurm GPU assignment visible; request a GPU or set USE_GPU=0.\n' >&2
    exit 1
fi

# COLMAP renamed these options in newer versions. Detect rather than assume.
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
extract_help="$(colmap feature_extractor -h 2>&1)"
match_help="$(colmap exhaustive_matcher -h 2>&1)"
extract_gpu=SiftExtraction.use_gpu
match_gpu=SiftMatching.use_gpu
if [[ "$extract_help" == *FeatureExtraction.use_gpu* ]]; then
    extract_gpu=FeatureExtraction.use_gpu
fi
if [[ "$match_help" == *FeatureMatching.use_gpu* ]]; then
    match_gpu=FeatureMatching.use_gpu
fi

mkdir -p -- "$(dirname -- "$workspace")"
# Atomic reservation: never reuse an existing database or reconstruction.
mkdir -- "$workspace"
ln -s -- "$images" "$workspace/images"
mkdir -- "$workspace/sparse"
exec > >(tee "$workspace/prep.log") 2>&1
printf 'Images (not copied): %s\nWorkspace: %s\n' "$images" "$workspace"
colmap -h
colmap feature_extractor \
    --database_path "$workspace/database.db" \
    --image_path "$workspace/images" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model PINHOLE \
    "--$extract_gpu" "$use_gpu"
colmap exhaustive_matcher \
    --database_path "$workspace/database.db" \
    "--$match_gpu" "$use_gpu"
colmap mapper \
    --database_path "$workspace/database.db" \
    --image_path "$workspace/images" \
    --output_path "$workspace/sparse"

shopt -s nullglob
models=("$workspace"/sparse/*/cameras.bin)
[[ ${#models[@]} -gt 0 ]] || { printf 'COLMAP produced no sparse reconstruction.\n' >&2; exit 1; }
for camera_file in "${models[@]}"; do
    model="$(dirname -- "$camera_file")"
    printf '\nReconstruction: %s\n' "$model"
    colmap model_analyzer --path "$model"
done
printf '\nReview registered camera counts and any disconnected models before training.\n'
printf 'No undistortion performed: this workflow assumes undistorted Isaac PINHOLE images.\n'
