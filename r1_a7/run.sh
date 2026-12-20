#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${R1_PYTHON:-python}"
mode=${1:-dry}
model=${2:-act}
usage() { echo "ROOT=dataset POLICY=checkpoint $0 {rerun|dry|real} {act|pi05} [options]"; }
case "$mode" in
    --help|-h) usage; exit 0 ;;
    rerun) args=(--mode=rerun) ;;
    dry) args=(--mode=real --dry_run=true) ;;
    real) args=(--mode=real --dry_run=false --enable_dex1=true) ;;
    *) usage; exit 2 ;;
esac
case "$model" in
    act) script=ACT_eval/eval_r1_a7.py; rate=30 ;;
    pi05) script=PI_eval/eval_r1_a7_pi.py; rate=10 ;;
    *) usage; exit 2 ;;
esac
if (( $# >= 2 )); then shift 2; else shift "$#"; fi
for opt in "$@"; do
    case "$opt" in --dry*|--mode*) echo "Select mode using the first argument" >&2; exit 2 ;; esac
done
entry="$here/unitree_lerobot/eval_robot/$script"
if [[ "${1:-}" == --help ]]; then exec "$python_bin" "$entry" --help; fi
: "${ROOT:?Set ROOT to a local LeRobot v3 dataset}"
: "${POLICY:?Set POLICY to the checkpoint directory}"
[[ -f "$ROOT/meta/info.json" ]] || { echo "Missing $ROOT/meta/info.json" >&2; exit 1; }
args+=(--repo_id="${REPO_ID:-local/black_label_up_r1a7}" --root="$ROOT"
       --inference_rate="${INFERENCE_RATE:-$rate}" --action_publish_rate=30
       --episode_index="${EPISODE:-0}" --max_steps="${MAX_STEPS:-0}"
       --lock_waist=true --visualization="${VIZ:-false}")
if [[ "$mode" != rerun ]]; then
    args+=(--net="${NET:?Set NET to the R1 interface}" --image_host="${IMAGE_HOST:?Set IMAGE_HOST to the R1 camera server}" --show_live_images="${LIVE_IMAGES:-true}")
fi
if [[ "$model" == act ]]; then
    if [[ -f "$POLICY/pretrained_model/config.json" ]]; then POLICY="$POLICY/pretrained_model"; fi
    [[ -f "$POLICY/config.json" ]] || { echo "Missing $POLICY/config.json" >&2; exit 1; }
    args+=(--policy.path="$POLICY")
else
    port=${PI_PORT:-8016}
    asset=${ASSET_ID:-local/black_label_up_r1a7}
    : "${OPENPI_DIR:?Set OPENPI_DIR to the OpenPI checkout}"
    [[ -d "$POLICY/params" && -f "$POLICY/assets/$asset/norm_stats.json" ]] || {
        echo "Check POLICY/params and POLICY/assets/$asset/norm_stats.json" >&2; exit 1; }
    args+=(--policy_host=127.0.0.1 --policy_port="$port" --openpi_client_src="$OPENPI_DIR/packages/openpi-client/src")
    if [[ -n "${PROMPT:-}" ]]; then args+=(--prompt="$PROMPT"); fi
    log=$(mktemp -t r1-pi05.XXXXXXXX)
    echo "Starting OpenPI server on port $port, log: $log"
    env -u PYTHONPATH "${PI_PYTHON:-$OPENPI_DIR/.venv/bin/python}" "$here/serve_pi05.py" \
        --checkpoint "$POLICY" --asset-id "$asset" --port "$port" >"$log" 2>&1 &
    pid=$!
    cleanup() { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
    trap cleanup EXIT
    for ((i=0; i<240; i++)); do
        kill -0 "$pid" 2>/dev/null || break
        grep -q 'server listening' "$log" && break
        sleep 1
    done
    if ! kill -0 "$pid" 2>/dev/null || ! grep -q 'server listening' "$log"; then
        tail -30 "$log" >&2; exit 1
    fi
fi
"$python_bin" "$entry" "${args[@]}" "$@"
