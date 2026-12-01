#!/usr/bin/env bash
# Follow the important lines of the NEWEST run (tools/run_mac.sh), and jump to the next run by itself.
#   tools/field/logs.sh          localization + agent events (no per-second pose lines)
#   tools/field/logs.sh all      everything
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-events}"
current=""
while true; do
    newest="$(ls -td "$REPO"/logs/run_* 2>/dev/null | head -1)"
    if [ -n "$newest" ] && [ "$newest" != "$current" ]; then
        [ -n "${TAIL_PID:-}" ] && kill "$TAIL_PID" 2>/dev/null
        current="$newest"
        echo; echo "===== $(basename "$current") ====="
        if [ "$MODE" = all ]; then
            tail -n +1 -F "$current"/localization.log "$current"/agent.log 2>/dev/null &
        else
            tail -n +1 -F "$current"/localization.log "$current"/agent.log 2>/dev/null \
                | grep --line-buffered -v -E "Field pose:|^$" &
        fi
        TAIL_PID=$!
    fi
    [ -z "$current" ] && echo "no run yet: start one in the 'run' tab" && sleep 5
    sleep 2
done
