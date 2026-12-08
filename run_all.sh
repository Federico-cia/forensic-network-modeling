#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
Rscript run_all.R "$@"

