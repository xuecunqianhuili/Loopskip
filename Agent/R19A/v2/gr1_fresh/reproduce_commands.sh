#!/usr/bin/env bash
set -eu
exec "$(cd "$(dirname "$0")/.." && pwd)/reproduce_commands.sh" "$@"
