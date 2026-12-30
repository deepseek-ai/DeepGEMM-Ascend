#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/tests:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export DG_JIT_CACHE_DIR="${DG_JIT_CACHE_DIR:-$PWD/build/960dt-cache}"
export DG_JIT_LAUNCH_TIMEOUT="${DG_JIT_LAUNCH_TIMEOUT:-60}"
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"

# The pinned DeepJIT looks up adv_api under aarch64-linux even on x86 hosts.
if [[ ! -d "$ASCEND_HOME_PATH/aarch64-linux/asc/include/adv_api" &&
      -d "$ASCEND_HOME_PATH/x86_64-linux/asc/include/adv_api" ]]; then
    home=$(realpath "$ASCEND_HOME_PATH")
    view="$DG_JIT_CACHE_DIR/toolkit-$(stat -Lc '%d-%i' "$home")"
    mkdir -p "$view"
    for entry in "$home"/*; do
        if [[ ${entry##*/} != aarch64-linux && ! -L "$view/${entry##*/}" ]]; then
            ln -s "$entry" "$view/"
        fi
    done
    if [[ ! -L "$view/aarch64-linux" ]]; then
        ln -s "$home/x86_64-linux" "$view/aarch64-linux"
    fi
    export ASCEND_HOME_PATH="$(realpath "$view")"
fi
python3 -u tests/run_960dt.py "$@"
