#!/usr/bin/env bash
# Executed in a separate shell: module changes never affect Isaac Sim's process.
set -eo pipefail

if [[ -z "${SLURM_JOB_ID:-}" || "$(hostname -s)" == login* ]]; then
    printf 'Run FFmpeg in a Slurm compute allocation, not on a login node.\n' >&2
    exit 1
fi

if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
        if [[ -r "$init" ]]; then
            source "$init"
            if type module >/dev/null 2>&1; then
                break
            fi
        fi
    done
fi
if ! type module >/dev/null 2>&1; then
    printf 'PACE module command unavailable. Initialize Lmod, or set FFMPEG to a working executable.\n' >&2
    exit 1
fi

# These are the versions reported by the user's PACE environment. Do not purge
# modules or manually force glibc/gcc-runtime dependencies; Lmod resolves them.
module load "${FFMPEG_COMPILER_MODULE:-gcc/12.3.0}" >&2
module load "${FFMPEG_MODULE:-ffmpeg/7.1-jm6ru4w}" >&2
command -v ffmpeg >/dev/null 2>&1 || { printf 'Module loading did not provide ffmpeg.\n' >&2; exit 1; }
exec ffmpeg "$@"
