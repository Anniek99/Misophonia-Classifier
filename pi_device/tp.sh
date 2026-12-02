#!/bin/bash
# Runs one of the scripts in this folder from ~/theraphono with its Python.
#   bash tp.sh detector.py --levels
#   bash tp.sh test_logic.py
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/theraphono" || exit 1
export TF_CPP_MIN_LOG_LEVEL=3
exec .venv/bin/python "$HERE/$1" "${@:2}"
