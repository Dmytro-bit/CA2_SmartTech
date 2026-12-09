#!/usr/bin/env bash
exec python3 "$(dirname -- "${BASH_SOURCE[0]}")/train_model.py" "$@"
