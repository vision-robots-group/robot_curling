#!/usr/bin/env bash
# Gazebo curling field with the rover (terminal 1, after `sim_mode`).
#   sim/gazebo.sh                         # window, rover at the default start (-3.8, 0, 0 deg)
#   sim/gazebo.sh --x -4 --y 1.5 --heading 90
#   sim/gazebo.sh --headless              # no window: faster, for sim/run_tests.py
# Then in terminal 2 (after `robot_mode`): tools/run_mac.sh --sim --goal penalty_mark
# Private ROS domain: $SIM_DOMAIN, default $VAR_SIM_DOMAIN (99), localhost only. Never the rover's.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUI=true; X=-3.8; Y=0.0; H=0.0; N=6
while [ $# -gt 0 ]; do
    case "$1" in
        --headless) GUI=false ;;
        --x) shift; X="$1" ;;
        --y) shift; Y="$1" ;;
        --heading) shift; H="$1" ;;
        --obstacles) shift; N="$1" ;;
        -h|--help) sed -n '2,8p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
    shift
done
if ! command -v gzserver >/dev/null 2>&1; then
    echo "gzserver not found: run 'sim_mode' in this terminal first" >&2; exit 1
fi
if pgrep -x gzserver >/dev/null; then
    echo "a gzserver is already running (pid $(pgrep -x gzserver | tr '\n' ' ')): stop it first (Ctrl-C in its terminal, or pkill -x gzserver)" >&2
    exit 1
fi
export ROS_DOMAIN_ID="${SIM_DOMAIN:-${VAR_SIM_DOMAIN:-99}}"
export ROS_LOCALHOST_ONLY=1
if [ "$ROS_DOMAIN_ID" = "${VAR_GROUP_ID:-18}" ]; then
    echo "refusing: ROS_DOMAIN_ID $ROS_DOMAIN_ID is the rover's domain" >&2; exit 1
fi
echo "[gazebo] ROS_DOMAIN_ID=$ROS_DOMAIN_ID (localhost only). First start can take ~1 min."
exec ros2 launch "$HERE/gazebo.launch.py" gui:=$GUI x:="$X" y:="$Y" heading:="$H" obstacles:="$N"
