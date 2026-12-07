#!/usr/bin/env bash
# Double-click launcher for Linux. Sets everything up once, then opens Nayan.
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is not installed."
  echo "Install it from https://www.python.org/downloads/ and run this again."
  read -r -p "Press Enter to close."
  exit 1
fi

if [ ! -d .venv ]; then
  echo "First run: setting up (about a minute)…"
  python3 -m venv .venv
fi
# a user-level pip config must not leak into the project's own environment
unset PIP_USER PIP_TARGET PIP_PREFIX
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -e .

echo
echo "Starting Nayan. Your browser should open at http://127.0.0.1:8765"
echo "Leave this window open. Press Ctrl+C to stop."
echo
nayan serve
