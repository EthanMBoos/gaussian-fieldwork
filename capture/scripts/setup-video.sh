#!/usr/bin/env bash
# Source this helper; only encoder child processes load compiler/FFmpeg modules.

setup_video_encoder() {
    local helper
    if [[ -n "${FFMPEG:-}" ]]; then
        # A user-specified encoder takes priority over the PACE module wrapper.
        unset FFMPEG_WRAPPER
    else
        export FFMPEG_WRAPPER="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/ffmpeg-pace.sh"
    fi
    printf 'Checking host video encoder (module loads isolated from simulator)...\n'
    helper="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../warehouse" && pwd -P)/encode_demo.py"
    # Use the exact same codec detection as the final encoder, not a separate
    # shell heuristic that still assumes libx264/CRF after printing a warning.
    if ! python3 "$helper" --check; then
        printf 'Warning: No usable video encoder detected. Dataset capture can continue; video frames will be retained for later encoding.\n' >&2
    fi
}
