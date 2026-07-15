#!/usr/bin/env bash
# Cleanup PIDs holding the rerun gRPC port, but ONLY when the
# program name reported by `ss -ltnpH` is "rerun" or "rerun_cli". This
# avoids killing an unrelated process that happens to be bound to the
# same port on a developer workstation (an earlier fallback extracted
# any pid regardless of its executable name).
#
# Usage:
#   cleanup_rerun_port.sh list <port>   — print matching pids, one per line
#   cleanup_rerun_port.sh term <port>   — send SIGTERM to matching pids
#   cleanup_rerun_port.sh kill <port>   — send SIGKILL to matching pids

set -u

list_rerun_port_pids() {
    local port="$1"
    ss -ltnpH 2>/dev/null \
        | awk -v p=":$port " '$0 ~ p' \
        | grep -oE 'users:\(\("(rerun|rerun_cli)",pid=[0-9]+' \
        | grep -oE 'pid=[0-9]+' \
        | cut -d= -f2 \
        | sort -u
}

action="${1:-}"
port="${2:-}"

if [ -z "$action" ] || [ -z "$port" ]; then
    echo "usage: $0 {list|term|kill} <port>" >&2
    exit 2
fi

case "$action" in
    list)
        list_rerun_port_pids "$port"
        ;;
    term)
        for pid in $(list_rerun_port_pids "$port"); do
            kill -TERM "$pid" 2>/dev/null || true
        done
        ;;
    kill)
        for pid in $(list_rerun_port_pids "$port"); do
            kill -KILL "$pid" 2>/dev/null || true
        done
        ;;
    *)
        echo "usage: $0 {list|term|kill} <port>" >&2
        exit 2
        ;;
esac
