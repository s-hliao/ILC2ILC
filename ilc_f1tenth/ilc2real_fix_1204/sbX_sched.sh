#!/bin/bash
# sbX_sched.sh: runs sbX_one.sh for the 12 items, at most 4 at a time (8 cores each, 32 <= 34), taskset 0-29.
cd "$(dirname "$(readlink -f "$0")")"
for s in 0 1 2; do for n in ours oursdr rmaN freePPON; do echo "$n $s"; done; done | xargs -P 4 -I{} bash sbX_one.sh "{}" 0-29
date > logs/sbX/DONE
