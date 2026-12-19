#!/bin/bash
# gpu_queue.sh JOBFILE "GPU:CORES GPU:CORES ..." (2026-12-07): one slot per entry; each JOBFILE line is a command with @G@ (GPU id) and @C@
# (core range) placeholders, pulled under flock (lines may be appended while it runs). Writes JOBFILE.done at the end.
J=$1; SLOTS=($2)
: > $J.next; echo 0 > $J.next
slot() { local g=${1%%:*} c=${1#*:}
  while true; do
    i=$(flock $J.lock bash -c "i=\$(cat $J.next); echo \$((i+1)) > $J.next; echo \$i")
    line=$(sed -n "$((i+1))p" $J); [ -z "$line" ] && break
    line=${line//@G@/$g}; bash -c "${line//@C@/$c}" < /dev/null
  done; }
for s in "${SLOTS[@]}"; do slot "$s" & done; wait
echo "$(date +%m-%d_%H:%M) DONE" > $J.done
