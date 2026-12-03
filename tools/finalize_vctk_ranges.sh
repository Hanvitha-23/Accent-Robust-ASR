#!/usr/bin/env bash
set -euo pipefail

# Finalize the six temporary byte ranges used for the current VCTK transfer.
# This refuses to alter the archive until every range has its exact size.
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VCTK_ROOT="$PROJECT_ROOT/data/vctk"
ARCHIVE="$VCTK_ROOT/VCTK-Corpus-0.92.zip"
PART_ROOT="$VCTK_ROOT/.vctk-parts"
TOTAL_SIZE=11747302977
PREFIX_SIZE=575879088
EXPECTED_MD5=8a6ba2946b36fcbef0212cad601f4bfa
STARTS=(575879088 2437783070 4299687052 6161591034 8023495016 9885398998)
SIZES=(1861903982 1861903982 1861903982 1861903982 1861903982 1861903979)

test "$(stat -c '%s' "$ARCHIVE")" -eq "$PREFIX_SIZE" || {
    echo "Archive prefix has changed; refusing ranged assembly." >&2
    exit 1
}

for index in 0 1 2 3 4 5; do
    part="$PART_ROOT/part$index"
    actual="$(stat -c '%s' "$part" 2>/dev/null || printf 0)"
    expected="${SIZES[$index]}"
    test "$actual" -eq "$expected" || {
        echo "part$index incomplete: $actual / $expected bytes" >&2
        exit 1
    }
done

truncate -s "$TOTAL_SIZE" "$ARCHIVE"
for index in 0 1 2 3 4 5; do
    dd if="$PART_ROOT/part$index" of="$ARCHIVE" bs=4M \
        seek="${STARTS[$index]}" oflag=seek_bytes conv=notrunc status=progress
done

printf '%s  %s\n' "$EXPECTED_MD5" "$ARCHIVE" | md5sum --check
bash "$PROJECT_ROOT/dataset/download_scripts/download_vctk.sh"
