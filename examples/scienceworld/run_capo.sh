#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
export EXP_NAME="${EXP_NAME:-scienceworld_capo}"

cd "$ROOT_DIR"
exec bash "$ROOT_DIR/examples/common/run_capo.sh" "$SCRIPT_DIR/run_ppo.sh" "$@"
