#!/usr/bin/env bash
# One Splatfacto trainer, with either known simulator cameras or COLMAP inputs.
set -euo pipefail

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'EOF'
Usage: bash splats/train/splatfacto.sh isaac|colmap DATA_DIRECTORY NEW_OUTPUT_DIRECTORY [TRAIN_OPTIONS...]

isaac:  DATA_DIRECTORY is an existing capture with transforms.json and images/.
        Uses simulator cameras and random Gaussian initialization.
colmap: DATA_DIRECTORY is a COLMAP workspace with images/ and sparse/0/.
        Uses estimated cameras and COLMAP point initialization.

Requires a Slurm GPU allocation and ns-train on PATH.
Output must be new and outside the repository. No images are copied/downsampled.
COLMAP_MODEL=sparse/1 selects a different reconstruction (default: sparse/0).
Extra ns-train options go before the data parser, e.g. --max-num-iterations 1000.
EOF
    exit 0
fi
[[ $# -ge 3 ]] || { printf 'Expected MODE DATA_DIRECTORY NEW_OUTPUT_DIRECTORY; see --help.\n' >&2; exit 1; }
mode="$1"
case "$mode" in
    isaac|colmap) ;;
    *) printf 'Mode must be isaac or colmap.\n' >&2; exit 1 ;;
esac
data="$(realpath -e -- "$2")"
output="$(realpath -m -- "$3")"
shift 3
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
case "$output/" in
    "$repo/"*) printf 'Training output must be outside the repository.\n' >&2; exit 1 ;;
esac
[[ -n "${SLURM_JOB_ID:-}" && "$(hostname -s)" != login* ]] || {
    printf 'Run training inside a Slurm GPU compute allocation.\n' >&2; exit 1;
}
[[ -n "${CUDA_VISIBLE_DEVICES:-}" || -n "${SLURM_JOB_GPUS:-}" ]] || {
    printf 'No Slurm GPU assignment visible.\n' >&2; exit 1;
}
command -v ns-train >/dev/null || { printf 'ns-train is not on PATH; activate the Nerfstudio environment first.\n' >&2; exit 1; }
[[ -d "$data/images" ]] || { printf 'Missing images/ in %s\n' "$data" >&2; exit 1; }

if [[ "$mode" == isaac ]]; then
    [[ -s "$data/transforms.json" ]] || { printf 'Missing transforms.json.\n' >&2; exit 1; }
    random_init=True
    parser=(nerfstudio-data --data "$data" --downscale-factor 1 --load-3D-points False)
else
    model="${COLMAP_MODEL:-sparse/0}"
    for file in cameras images points3D; do
        [[ -s "$data/$model/$file.bin" || -s "$data/$model/$file.txt" ]] || {
            printf 'Missing COLMAP %s in %s/%s\n' "$file" "$data" "$model" >&2; exit 1;
        }
    done
    random_init=False
    parser=(colmap --data "$data" --images-path images --colmap-path "$model"
            --downscale-factor 1 --load-3D-points True)
fi

mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
exec > >(tee "$output/train.log") 2>&1
command=(ns-train splatfacto --output-dir "$output" --experiment-name "$mode"
         --vis tensorboard --machine.seed 42
         --pipeline.model.random-init "$random_init" "$@" "${parser[@]}")
printf 'Command: '
printf '%q ' "${command[@]}"
printf '\n'
"${command[@]}"
