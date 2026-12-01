#!/usr/bin/env bash
# Re-encode an existing experiment; no Isaac Sim and no GPU required.
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" || "$(hostname -s)" == login* ]]; then
    printf 'Run encoding inside a Slurm compute allocation (CPU is sufficient).\n' >&2
    exit 1
fi
if [[ $# -ne 1 ]]; then
    printf 'Usage: bash run-encode.sh /path/to/preview-NNNN\n' >&2
    exit 1
fi
CAPTURE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$CAPTURE_DIR/../scripts/setup-video.sh"
setup_video_encoder
exec python3 "$CAPTURE_DIR/encode_demo.py" "$1"
