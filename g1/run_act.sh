#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${ROOT_MODE:-fixed}" in
    fixed) script=eval_act_g1_48s_94a_smpl_new505.py ;;
    odom) script=eval_act_g1_48s_94a_smpl_odom.py ;;
    *) echo "ROOT_MODE must be fixed or odom" >&2; exit 2 ;;
esac
exec "${G1_PYTHON:-python}" "$here/$script" "$@"
