#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OPENPI_ROOT=${OPENPI_ROOT:-$PWD/openpi}
OPENPI_ENV=${OPENPI_ENV:-$OPENPI_ROOT/.venv-openpi}
OPENPI_PYTHON=$OPENPI_ENV/bin/python
CHECKPOINT=${OPENPI05_CHECKPOINT:-checkpoints/g1/pi05}
CHECKPOINT_STEP=${OPENPI05_CHECKPOINT_STEP:-latest}
ASSET_ID=${OPENPI05_ASSET_ID:-local/lerobot_v2_9.1_black_label_up_and_parcel_sorting}
POLICY_HOST=${OPENPI05_POLICY_HOST:-127.0.0.1}
POLICY_PORT=${OPENPI05_POLICY_PORT:-8014}
DENOISING_STEPS=${OPENPI05_DENOISING_STEPS:-10}
SERVER_LOG=${OPENPI05_SERVER_LOG:-/tmp/openpi05_g1_$POLICY_PORT.log}

# Keep server and client selections aligned when these options are supplied on
# the command line. Both --option VALUE and --option=VALUE forms are accepted.
USER_ARGS=("$@")
for ((i=0; i<${#USER_ARGS[@]}; i++)); do
    arg=${USER_ARGS[$i]}
    case "$arg" in
        --checkpoint) CHECKPOINT=${USER_ARGS[$((i+1))]} ;;
        --checkpoint=*) CHECKPOINT=${arg#*=} ;;
        --checkpoint-step) CHECKPOINT_STEP=${USER_ARGS[$((i+1))]} ;;
        --checkpoint-step=*) CHECKPOINT_STEP=${arg#*=} ;;
        --asset-id) ASSET_ID=${USER_ARGS[$((i+1))]} ;;
        --asset-id=*) ASSET_ID=${arg#*=} ;;
        --policy-host) POLICY_HOST=${USER_ARGS[$((i+1))]} ;;
        --policy-host=*) POLICY_HOST=${arg#*=} ;;
        --policy-port) POLICY_PORT=${USER_ARGS[$((i+1))]} ;;
        --policy-port=*) POLICY_PORT=${arg#*=} ;;
        --denoising-steps) DENOISING_STEPS=${USER_ARGS[$((i+1))]} ;;
        --denoising-steps=*) DENOISING_STEPS=${arg#*=} ;;
    esac
done

READ_ONLY=false
for arg in "${USER_ARGS[@]}"; do
    if [[ "$arg" == "--preflight" || "$arg" == "--inspect-checkpoint" || "$arg" == "--help" || "$arg" == "-h" ]]; then
        READ_ONLY=true
    fi
done

run_client() {
    export MPLCONFIGDIR=/tmp/openpi05_g1_mplconfig
    "${G1_PYTHON:-python}" "$ROOT/eval_openpi05_g1_wired_smpl_new505.py" \
        --checkpoint "$CHECKPOINT" \
        --checkpoint-step "$CHECKPOINT_STEP" \
        --asset-id "$ASSET_ID" \
        --policy-host "$POLICY_HOST" \
        --policy-port "$POLICY_PORT" \
        --denoising-steps "$DENOISING_STEPS" \
        --net enp131s0 \
        --server 192.168.123.164 \
        --port 5555 \
        --eef brainco_hand \
        --lang "orient_label_up_and_transfer_conveyor" \
        --freq 30 \
        --max-action-steps 50 \
        --replan-threshold 32 \
        --chunk-blend-frames 10 \
        --seed 42 \
        --async-inference \
        --sensor-timeout 0.5 \
        --max-publish-seconds 0 \
        --root-mode filtered \
        --pelvis-ema-prev 0.88 \
        --torso-ema-prev 0.70 \
        --root-ema-prev 0.80 \
        --arm-ema-prev 0.78 \
        --leg-ema-prev 0.82 \
        --wrist-ema-prev 0.75 \
        --max-joint-step 0.03 \
        --max-wrist-step 0.08 \
        --max-root-step 0.008 \
        --max-root-rot-deg 1.5 \
        --max-hand-step 0.05 \
        "${USER_ARGS[@]}"
}

if [[ "$READ_ONLY" == true ]]; then
    run_client
    exit $?
fi

if [[ ! -x "$OPENPI_PYTHON" ]]; then
    echo "OpenPI pi0.5 environment is not installed: $OPENPI_PYTHON" >&2
    echo "  See README.md for the OpenPI environment." >&2
    exit 1
fi
for module in jax flax orbax.checkpoint zmq msgpack; do
    if ! env -u PYTHONPATH "$OPENPI_PYTHON" -c "import $module" >/dev/null 2>&1; then
        echo "OpenPI environment is missing '$module': $OPENPI_PYTHON" >&2
        echo "See README.md for the OpenPI environment." >&2
        exit 1
    fi
done

if [[ "$POLICY_HOST" != "127.0.0.1" && "$POLICY_HOST" != "localhost" ]]; then
    echo "The one-click launcher only starts a loopback policy server; got $POLICY_HOST" >&2
    exit 1
fi

if "$OPENPI_PYTHON" - "$POLICY_PORT" <<'PY' >/dev/null 2>&1
import socket
import sys

with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=0.2):
    pass
PY
then
    echo "Policy port 127.0.0.1:$POLICY_PORT is already in use; stop the old server first." >&2
    exit 1
fi

SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "Starting local OpenPI pi0.5 server; log: $SERVER_LOG"
env -u PYTHONPATH \
    OPENPI_ROOT="$OPENPI_ROOT" \
    PSI_HOME="$OPENPI_ROOT" \
    DATA_HOME=${DATA_HOME:-$OPENPI_ROOT/data} \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=${OPENPI05_GPU_MEMORY_FRACTION:-0.80} \
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
    HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} \
    TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1} \
    "$OPENPI_PYTHON" "$ROOT/serve_openpi05_parcel_sorting.py" \
        --openpi-root "$OPENPI_ROOT" \
        --checkpoint "$CHECKPOINT" \
        --checkpoint-step "$CHECKPOINT_STEP" \
        --asset-id "$ASSET_ID" \
        --bind 127.0.0.1 \
        --port "$POLICY_PORT" \
        --action-horizon 50 \
        --denoising-steps "$DENOISING_STEPS" \
        --seed 42 \
        >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

ready=false
for ((attempt=0; attempt<240; attempt++)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "OpenPI server exited during startup. Last log lines:" >&2
        tail -n 80 "$SERVER_LOG" >&2
        exit 1
    fi
    if "$OPENPI_PYTHON" - "$ROOT" "$POLICY_PORT" <<'PY' >/dev/null 2>&1
import sys
import zmq

sys.path.insert(0, sys.argv[1])
from openpi05_rpc import packb, unpackb

ctx = zmq.Context()
sock = ctx.socket(zmq.REQ)
sock.setsockopt(zmq.LINGER, 0)
sock.connect(f"tcp://127.0.0.1:{int(sys.argv[2])}")
sock.send(packb({"op": "ping"}))
if not sock.poll(500, zmq.POLLIN):
    raise TimeoutError("server not ready")
metadata = unpackb(sock.recv())
assert metadata.get("ok") and metadata.get("state_dim") in (41, 48) and metadata.get("action_dim") == 94
sock.close(0)
ctx.term()
PY
    then
        ready=true
        break
    fi
    sleep 1
done
if [[ "$ready" != true ]]; then
    echo "Timed out waiting for the OpenPI server. Last log lines:" >&2
    tail -n 80 "$SERVER_LOG" >&2
    exit 1
fi

echo "OpenPI server ready (pid=$SERVER_PID); starting wired DDS client"
set +e
run_client
status=$?
set -e
exit "$status"
