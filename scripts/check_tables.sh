#!/usr/bin/env bash
# Regenerate the report's tables from the committed result reports (no artifacts needed, a few seconds) and check that
# they are unchanged. scripts/92_tables.py also checks each number against the reports it is read from.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/92_tables.py > /dev/null
git diff --exit-code -- report/tables && echo "tables: identical to the committed ones"
