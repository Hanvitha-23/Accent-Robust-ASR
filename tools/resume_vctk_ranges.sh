#!/usr/bin/env bash
set -euo pipefail

# Resume the six VCTK byte-range files. Do not run this while another VCTK
# curl/wget process is active. Each range is independently restartable.
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PART_ROOT="$PROJECT_ROOT/data/vctk/.vctk-parts"
URL='https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content'
STARTS=(575879088 2437783070 4299687052 6161591034 8023495016 9885398998)
ENDS=(2437783069 4299687051 6161591033 8023495015 9885398997 11747302976)

mkdir -p "$PART_ROOT"

resume_one() {
    local index="$1" part resume marker base end size next marker_start
    part="$PART_ROOT/part$index"
    resume="$part.resume"
    marker="$resume.start"
    base="${STARTS[$index]}"
    end="${ENDS[$index]}"
    touch "$part"

    # Preserve a partial prior request: it is a contiguous continuation whose
    # absolute starting offset is recorded alongside it.
    if [ -s "$resume" ] && [ -f "$marker" ]; then
        size="$(stat -c '%s' "$part")"
        marker_start="$(<"$marker")"
        test "$marker_start" -eq "$((base + size))" || {
            echo "part$index resume marker mismatch" >&2
            return 1
        }
        dd if="$resume" of="$part" bs=4M seek="$size" \
            oflag=seek_bytes conv=notrunc status=none
        rm -f "$resume" "$marker"
    fi

    size="$(stat -c '%s' "$part")"
    next="$((base + size))"
    if [ "$next" -gt "$end" ]; then
        echo "part$index already complete"
        return 0
    fi

    printf '%s\n' "$next" > "$marker"
    if curl -fL --retry 20 --retry-delay 5 --range "$next-$end" \
        -o "$resume" "$URL"; then
        dd if="$resume" of="$part" bs=4M seek="$size" \
            oflag=seek_bytes conv=notrunc status=none
        rm -f "$resume" "$marker"
    else
        echo "part$index paused; rerun this script to continue" >&2
        return 1
    fi
}

pids=()
for index in 0 1 2 3 4 5; do
    resume_one "$index" &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
test "$failed" -eq 0 || exit 1

bash "$PROJECT_ROOT/tools/finalize_vctk_ranges.sh"
