#!/usr/bin/env bash
set -euo pipefail

# Download VCTK 0.92 and expose the layout expected by vctk_dataset.py.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)/data"
VCTK_ROOT="$DATA_ROOT/vctk"
ARCHIVE="$VCTK_ROOT/VCTK-Corpus-0.92.zip"
URL='https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip?sequence=2&isAllowed=y'
EXPECTED_MD5='8a6ba2946b36fcbef0212cad601f4bfa'

mkdir -p "$VCTK_ROOT"

if [ ! -f "$ARCHIVE" ] || ! printf '%s  %s\n' "$EXPECTED_MD5" "$ARCHIVE" | md5sum --check --status; then
    echo "Downloading/resuming VCTK Corpus 0.92 (~11 GB)..."
    wget -c "$URL" -O "$ARCHIVE"
fi

echo "Verifying published VCTK MD5 checksum..."
printf '%s  %s\n' "$EXPECTED_MD5" "$ARCHIVE" | md5sum --check

echo "Extracting without overwriting existing files..."
unzip -nq "$ARCHIVE" -d "$VCTK_ROOT"

# The archive contains VCTK-Corpus-0.92/ but the repository builder expects
# these entries directly below data/vctk/. Keep the audio in place and link it.
EXTRACTED_ROOT="$VCTK_ROOT/VCTK-Corpus-0.92"
for entry in speaker-info.txt txt wav48_silence_trimmed; do
    if [ ! -e "$VCTK_ROOT/$entry" ]; then
        ln -s "$EXTRACTED_ROOT/$entry" "$VCTK_ROOT/$entry"
    fi
done

for entry in speaker-info.txt txt wav48_silence_trimmed; do
    test -e "$VCTK_ROOT/$entry" || {
        echo "Missing required VCTK entry: $VCTK_ROOT/$entry" >&2
        exit 1
    }
done

echo "VCTK is ready at: $VCTK_ROOT"
