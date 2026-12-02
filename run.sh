#!/usr/bin/env bash
set -euo pipefail
# Craft Anything's AppImage exports ARGV0, which causes Zsh to override argv[0]
# and break rustup's multi-call proxy dispatch. Unset it before running Cargo.
unset ARGV0
cd "$(dirname "$0")"
exec cargo run -- "$@"
