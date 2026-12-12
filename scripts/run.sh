#!/usr/bin/env bash
# Project command runner for Linux/WSL. Usage: ./scripts/run.sh [info|test|train] [args]
# Installs nothing; PYTHONPATH is set for the child process only.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cmd="${1:-info}"
[ "$#" -gt 0 ] && shift

if [ -x "$root/.venv/bin/python" ]; then py="$root/.venv/bin/python"; else py="$(command -v python3 || true)"; fi
[ -n "$py" ] || { echo "ERROR: no python3 found." >&2; exit 1; }

case "$cmd" in
  info)  echo "CSE383 energy-efficiency project. Commands: test | train. Data present; training blocks until D1-D4 are resolved." ;;
  test)  cd "$root" && "$py" -m pytest -q "$@" ;;
  train) PYTHONPATH="$root/src" "$py" -m cse383_pipeline.train "$@" ;;
  *)     echo "Unknown command: $cmd (use info|test|train)" >&2; exit 1 ;;
esac
