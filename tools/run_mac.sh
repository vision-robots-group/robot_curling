#!/usr/bin/env bash
# Mac side of a curling run. Default: pan-tilt ON (start-up sweep + sweet-spot lock, aim_mode lock);
# --no-pan = the setup of the first successful runs (pan-tilt fixed forward, no sweep).
# The rover runs only its drivers; everything else runs here. Ctrl-C stops all (agent first,
# then a zero /cmd_vel so the rover halts).
#
#   ON THE ROVER first (each ONCE): bringup_lidar.launch.py, camera.launch.py, oak_d_lite.launch.py
#   (pan-tilt: tools/patch_rover_jsp.sh must have been run on the rover once, else the camera never moves)
#
#   1. markers        marker_detection_pkg two_cameras.launch.py (2 detectors + fusion)
#   2. viewer         tools/live_rerun.py --show all (Rerun window)
#   3. lidar_hist     object_detection_pkg detector (/obj_detect)
#   4. localization   control_localization_pkg localization (moves the pan-tilt; --no-pan: fixed)
#   5. bag            ros2 bag record (real rover: always, --no-bag = off; --sim: only with --bag)
#   6. agent          obstacle_avoidance_pkg avoidance, started after you press Enter
#                     (and only when you want: the script first waits for an anchored /field_pose)
#
# Usage (Mac, in a terminal where `robot_mode` was run, from robot_curling/):
#   tools/run_mac.sh --goal goal_corner_left              # v_max 0.3 (as tested)
#   tools/run_mac.sh --goal penalty_mark --vmax 0.5 --bag
#   tools/run_mac.sh --no-agent                            # everything except driving (localization check)
#   tools/run_mac.sh --no-pan                              # pan-tilt fixed forward (camera_auto + sweep off)
#   tools/run_mac.sh --sim --goal penalty_mark             # against Gazebo (sim/gazebo.sh), not the rover
# Options: --goal NAME  --vmax V  --no-agent  --no-viewer  --bag  --no-bag  --no-pan  --yes (no Enter before the agent)
#          --anchor-timeout S (default 15)  --config FILE  --sim
#          --start X,Y,HEADING_DEG  where the rover starts (field frame); used ONLY if the start-up look
#                   finds no usable marker: it then drives on odometry from there (markers correct it later)
#          --sound  your song while driving + 2-3 fun phrases (rover speaker; --sim: Mac speakers).
#                   Files first: python3 tools/sound/make_sounds.py --upload   (see tools/sound/)
#   --sim: private domain $SIM_DOMAIN (default $VAR_SIM_DOMAIN = 99), localhost only, sim time,
#          config = sim/generated/config_sim.yaml (rebuilt from config.yaml each start)
# Logs (and the bag): logs/run_<timestamp>/

set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$REPO/config.yaml"
WS_SETUP="${WS_SETUP:-$HOME/var_course/ros_ws/install_ros_env/setup.bash}"
CALIB_WAIT="${CALIB_WAIT:-6}"   # s; the gyro bias is measured while the rover stands still

GOAL=""
VMAX="0.3"
RUN_AGENT=1
RUN_VIEWER=1
RECORD=""         # bag: on for the real rover (--no-bag: off), off in --sim (--bag: on)
PAN=1
ASK=1
ANCHOR_TIMEOUT=15
SIM=0
START=""
SOUND=0

while [ $# -gt 0 ]; do
    case "$1" in
        --goal)     shift; GOAL="${1:-}" ;;
        --vmax)     shift; VMAX="${1:-0.3}" ;;
        --no-agent) RUN_AGENT=0 ;;
        --no-viewer) RUN_VIEWER=0 ;;
        --bag)      RECORD=1 ;;
        --no-bag)   RECORD=0 ;;
        --no-pan)   PAN=0 ;;
        --pan)      PAN=1 ;;
        --yes)      ASK=0 ;;
        --anchor-timeout) shift; ANCHOR_TIMEOUT="${1:-15}" ;;
        --config)   shift; CONFIG="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")" ;;
        --sim)      SIM=1 ;;
        --start)    shift; START="${1:-}" ;;
        --sound)    SOUND=1 ;;
        -h|--help)  sed -n '2,33p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
    shift
done

GOALS="penalty_mark goal_corner_right goal_corner_left penalty_corner_right penalty_corner_left"
if [ -n "$GOAL" ] && ! echo " $GOALS " | grep -q " $GOAL "; then
    echo "unknown goal '$GOAL'; use one of: $GOALS" >&2; exit 1
fi

# ---- environment ------------------------------------------------------------------------------
if ! command -v ros2 >/dev/null 2>&1; then
    echo "ros2 not found: run 'robot_mode' in this terminal first" >&2; exit 1
fi
if [ -z "${ROS_DOMAIN_ID:-}" ]; then
    echo "ROS_DOMAIN_ID not set: run 'robot_mode' first" >&2; exit 1
fi
if [ "$SIM" = 1 ]; then
    # Gazebo (sim/gazebo.sh): private domain, never the rover's; every node on the simulation clock
    export ROS_DOMAIN_ID="${SIM_DOMAIN:-${VAR_SIM_DOMAIN:-99}}" ROS_LOCALHOST_ONLY=1
    if [ "$ROS_DOMAIN_ID" = "${VAR_GROUP_ID:-18}" ]; then
        echo "refusing: --sim on the rover's domain $ROS_DOMAIN_ID" >&2; exit 1
    fi
    python3 "$REPO/sim/make_sim.py" --config "$CONFIG" --config-only || exit 1
    CONFIG="$REPO/sim/generated/config_sim.yaml"
fi
set +u   # ROS setup scripts use unset variables
# re-source the workspace: a terminal opened before the last build does not know new packages
[ -f "$WS_SETUP" ] && source "$WS_SETUP" || { echo "no $WS_SETUP: run 'cb' first" >&2; exit 1; }
set -u
for pkg in marker_detection_pkg control_localization_pkg object_detection_pkg obstacle_avoidance_pkg; do
    ros2 pkg prefix "$pkg" >/dev/null 2>&1 || { echo "package $pkg not built: run 'cb'" >&2; exit 1; }
done

[ -z "$RECORD" ] && RECORD=$((1 - SIM))
LOGDIR="$REPO/logs/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"
echo "[run_mac] ROS_DOMAIN_ID=$ROS_DOMAIN_ID  goal=${GOAL:-config.yaml}  v_max=$VMAX  pan-tilt=$([ $PAN = 1 ] && echo auto || echo fixed)$([ $SIM = 1 ] && echo '  SIMULATION')"
echo "[run_mac] logs: $LOGDIR"

# ---- rover check: are the drivers running? -----------------------------------------------------
if [ "$SIM" = 1 ]; then
    TOPICS="$(ros2 topic list --no-daemon 2>/dev/null)"
    NEED="/clock /scan /odom /imu/data_raw /pt/image_raw /oak/rgb/image_raw /ugv/joint_states"
else
    TOPICS="$(ros2 topic list 2>/dev/null)"
    NEED="/scan /odom /imu/data_raw /image_rect/compressed /oak/rgb/image_raw/compressed"
fi
missing=""
for t in $NEED; do
    echo "$TOPICS" | grep -qx "$t" || missing="$missing $t"
done
if [ -n "$missing" ] && [ "$SIM" = 1 ]; then
    echo "[run_mac] Gazebo not running on domain $ROS_DOMAIN_ID (missing:$missing): start sim/gazebo.sh first (after sim_mode)" >&2
    exit 1
elif [ -n "$missing" ]; then
    echo "[run_mac] WARNING: not on the network:$missing"
    echo "          start bringup / camera / oak on the rover (domain $ROS_DOMAIN_ID). Continuing anyway."
fi

# ---- start / stop ---------------------------------------------------------------------------
# Each node runs in its own session/process group (so the whole launch tree can be stopped) with
# SIGINT back to default: a script's background jobs ignore SIGINT otherwise, and nodes would only
# stop with KILL. macOS has no `setsid` command, so python does it.
detach() {
    exec python3 -c 'import os, signal, sys
os.setsid(); signal.signal(signal.SIGINT, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT}); os.execvp(sys.argv[1], sys.argv[1:])' "$@"
}
NAMES=()
PIDS=()
start() { # start <name> <command...>
    local name="$1"; shift
    echo "[run_mac] starting $name"
    detach "$@" </dev/null >"$LOGDIR/$name.log" 2>&1 &
    NAMES+=("$name")
    PIDS+=($!)
}

alive() { # alive <pid>: running (a finished child stays a zombie until waited for: kill -0 still works on it)
    local s; s="$(ps -o stat= -p "$1" 2>/dev/null)"
    [ -n "$s" ] && [ "${s#Z}" = "$s" ]
}

wait_gone() { # wait_gone <tenths of a second> <pid...>
    local n="$1"; shift
    for _ in $(seq "$n"); do
        local any=0 p
        for p in "$@"; do alive "$p" && any=1; done
        [ "$any" = 0 ] && return 0
        sleep 0.1
    done
    return 1
}

stop_all() {
    trap - EXIT
    trap '' INT TERM HUP
    echo; echo "[run_mac] stopping (agent first)..."
    local i rest=()
    for ((i = 0; i < ${#PIDS[@]}; i++)); do
        if [ "${NAMES[$i]}" = agent ]; then
            kill -INT -- "-${PIDS[$i]}" 2>/dev/null
            wait_gone 30 "${PIDS[$i]}"
            # the agent is gone: make sure the rover stands still
            ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}" >/dev/null 2>&1
        else
            rest+=("${PIDS[$i]}")
        fi
    done
    for pid in ${rest[@]+"${rest[@]}"}; do kill -INT -- "-$pid" 2>/dev/null; done
    wait_gone 100 ${rest[@]+"${rest[@]}"}   # up to 10 s: the bag writes its metadata when it stops
    for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null; done
    wait 2>/dev/null
    echo "[run_mac] stopped. Logs: $LOGDIR"
}
trap stop_all EXIT
trap 'exit 130' INT TERM HUP

AGENT_GOAL=()
[ -n "$GOAL" ] && AGENT_GOAL=(-p "goal_name:=$GOAL")
START_ARGS=()
if [ -n "$START" ]; then
    START_ARGS=(-p "use_start_pose:=true" -p "start_pose:=[$(echo "$START" | awk -F, '{printf "%.3f, %.3f, %.3f", $1, $2, $3}')]")
    echo "[run_mac] start pose $START (used only if no marker is found at the start)"
fi

start markers ros2 launch marker_detection_pkg two_cameras.launch.py config:="$CONFIG"
if [ "$RUN_VIEWER" = 1 ]; then
    VIEW_ARGS=(--show all --config "$CONFIG")
    [ "$SIM" = 1 ] && VIEW_ARGS+=(--sim)
    [ -n "$GOAL" ] && VIEW_ARGS+=(--target "$GOAL")
    start viewer python3 "$REPO/tools/live_rerun.py" "${VIEW_ARGS[@]}"
fi
start lidar_hist ros2 run object_detection_pkg detector --ros-args --params-file "$CONFIG"
echo "[run_mac] keep the rover STILL: gyro calibration (${CALIB_WAIT}s)"
start localization ros2 run control_localization_pkg localization --ros-args --params-file "$CONFIG" \
    -p "camera_auto:=$([ $PAN = 1 ] && echo true || echo false)" \
    -p "calib_sweep:=$([ $PAN = 1 ] && echo true || echo false)" ${START_ARGS[@]+"${START_ARGS[@]}"}
if [ "$RECORD" = 1 ]; then
    start bag ros2 bag record -o "$LOGDIR/bag" \
        /scan /odom /imu/data_raw /cmd_vel /tf /tf_static /ugv/joint_states /ugv/pt_cmd \
        /field_pose /field_pose_cov /obj_detect /detected_markers /detected_markers_pt /detected_markers_oak \
        /detected_markers_pt_moving /localization/status /agent/state /agent/park_map \
        /camera_info /oak/rgb/camera_info /rosout
fi
sleep "$CALIB_WAIT"

# ---- wait until localization is anchored (frame "map") -------------------------------------
if [ "$RUN_AGENT" = 1 ]; then
    echo "[run_mac] waiting up to ${ANCHOR_TIMEOUT}s for the first marker fix (status tag: TRACKING)..."
    python3 - "$ANCHOR_TIMEOUT" <<'EOF'
import sys, time
import rclpy
from geometry_msgs.msg import PoseStamped
rclpy.init()
node = rclpy.create_node('run_mac_anchor_check')
state = {}
node.create_subscription(PoseStamped, '/field_pose', lambda m: state.update(frame=m.header.frame_id,
                         x=m.pose.position.x, y=m.pose.position.y), 10)
end = time.time() + float(sys.argv[1])
while time.time() < end and state.get('frame') != 'map':
    rclpy.spin_once(node, timeout_sec=0.2)
if state.get('frame') == 'map':
    print(f"[run_mac] ANCHORED at x={state['x']:+.2f} y={state['y']:+.2f}")
elif state:
    print("[run_mac] NOT anchored yet (frame odom): no marker pair / close marker in view. "
          "The agent looks around on the spot, then explores (avoidance on) until it finds markers.")
else:
    print("[run_mac] no /field_pose at all: check logs/.../localization.log")
EOF
    if [ "$ASK" = 1 ]; then
        echo "[run_mac] press ENTER to start the agent (the rover DRIVES), or Ctrl-C to stop everything"
        read -r _
    fi
    if [ "$SOUND" = 1 ]; then
        start sound python3 "$REPO/tools/sound/sound_node.py" --player "$([ "$SIM" = 1 ] && echo mac || echo rover)"
    fi
    start agent ros2 run obstacle_avoidance_pkg avoidance --ros-args --params-file "$CONFIG" \
        ${AGENT_GOAL[@]+"${AGENT_GOAL[@]}"} -p "v_max:=$VMAX"
    echo "[run_mac] agent running. Ctrl-C stops the rover."
else
    echo "[run_mac] agent NOT started (--no-agent): the rover will not drive"
fi
echo "[run_mac] tail a log:  tail -f $LOGDIR/agent.log"

# stop everything if any node dies (the bag, the viewer and the sound may stop on their own: ignored)
DONE_SHOWN=0
while true; do
    if [ "$DONE_SHOWN" = 0 ] && grep -q -- '-> DONE' "$LOGDIR/agent.log" 2>/dev/null; then
        DONE_SHOWN=1
        printf '\a\n==================== DONE ====================\n'
        grep -- '-> DONE' "$LOGDIR/agent.log" | tail -1 | sed 's/^.*-> DONE/DONE/'
        echo "Ctrl-C, then start the next run."
    fi
    for ((i = 0; i < ${#PIDS[@]}; i++)); do
        case "${NAMES[$i]}" in viewer|bag|sound) continue ;; esac
        if ! alive "${PIDS[$i]}"; then
            echo "[run_mac] ${NAMES[$i]} exited: stopping all. See $LOGDIR/${NAMES[$i]}.log"
            exit 1
        fi
    done
    sleep 1
done
