#!/usr/bin/env bash
# Regenerate the report's tables from the committed result reports (no artifacts needed, a few seconds) and check that
# they are unchanged. scripts/92_tables.py also checks each number against the reports it is read from. Works in a Git
# checkout and in an unpacked archive without .git: the tables are compared with a copy taken before regeneration.
set -euo pipefail
cd "$(dirname "$0")/.."
before=$(mktemp -d)
trap 'rm -rf "$before"' EXIT
cp -p report/tables/*.tex "$before"/
python3 scripts/92_tables.py > /dev/null
if diff -r -q "$before" report/tables > /dev/null; then
  echo "tables: identical to the committed ones"
else
  diff -r "$before" report/tables || true
  cp -p "$before"/*.tex report/tables/
  echo "tables: DIFFER from the committed ones (shown above; the committed tables were restored)"
  exit 1
fi
