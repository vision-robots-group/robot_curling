#!/usr/bin/env bash
# One rover driver in this terminal tab, over SSH (field workspace: workspaces/field.code-workspace).
#   tools/field/rover.sh bringup    lidar, wheels/odom, IMU, joint states (bringup_lidar.launch.py)
#   tools/field/rover.sh oak        OAK-D Lite camera
#   tools/field/rover.sh camera     pan-tilt camera
#   tools/field/rover.sh shell      a shell in the rover's container (ROS sourced)
# Ctrl+C stops that driver (on the rover too). Up arrow + Enter starts it again.
# The container is started first if needed (= ssh rover; source ~/ugv_ws/ros2_humble.sh).
# SSH hosts `rover` and `rover-docker` come from ~/.ssh/config (ControlMaster: the bringup tab asks
# the password once, the other tabs reuse its connection). No password at all: once
#   ssh-copy-id -i ~/.ssh/id_ed25519.pub rover ; ssh-copy-id -i ~/.ssh/id_ed25519.pub rover-docker
set -u
WHAT="${1:-shell}"
ROVER="${ROVER:-rover}"
DOCKER="${ROVER_DOCKER:-rover-docker}"
DOMAIN="${VAR_GROUP_ID:-18}"
ENV="export ROS_DOMAIN_ID=$DOMAIN; source /home/ws/ugv_ws/install/setup.bash"

case "$WHAT" in
    bringup) KILL="[u]gv_bringup|[u]gv_driver|[b]ringup_lidar"; CMD="ros2 launch ugv_bringup bringup_lidar.launch.py use_rviz:=false" ;;
    oak)     KILL="[o]ak_d_lite|[d]epthai";               CMD="ros2 launch ugv_vision oak_d_lite.launch.py" ;;
    camera)  KILL="[c]amera.launch.py|[u]sb_cam";         CMD="ros2 launch ugv_vision camera.launch.py" ;;
    shell)   KILL="";                                     CMD="" ;;
    *) echo "usage: $0 bringup|oak|camera|shell" >&2; exit 1 ;;
esac

remote() {   # remote <command>: interactive (Ctrl+C reaches the rover); exit 255 = no connection
    ssh -t -o ConnectTimeout=5 "$DOCKER" "$1"
}
if [ "$WHAT" = shell ]; then
    RCMD="$ENV; echo 'rover container: ROS sourced, domain $DOMAIN'; exec bash"
else
    # stop an old copy of this driver first (a second one fights over the serial port / camera);
    # (not this shell itself: its command line contains the same words; it becomes the launch by exec)
    RCMD="$ENV; for p in \$(pgrep -f '$KILL'); do [ \$p != \$\$ ] && kill \$p; done; sleep 1; echo '[rover] starting: $CMD'; exec $CMD"
fi

echo "[rover] $WHAT: connecting to $DOCKER (ROS_DOMAIN_ID=$DOMAIN) ..."
if [ "$WHAT" != bringup ]; then
    # reuse the connection the bringup tab opened (~/.ssh/config ControlMaster): no second password
    for _ in $(seq 30); do ssh -O check "$DOCKER" 2>/dev/null && break; sleep 2; done
fi
for attempt in $(seq 30); do
    remote "$RCMD"
    rc=$?
    [ "$rc" != 255 ] && exit "$rc"          # it ran (and was stopped): done
    if [ "$WHAT" = bringup ] && [ "$attempt" = 1 ]; then
        echo "[rover] container not reachable: starting it (ssh $ROVER, ros2_humble.sh)"
        ssh -t "$ROVER" 'bash -ic "source ~/ugv_ws/ros2_humble.sh"; exit 0'
    fi
    echo "[rover] waiting for the rover container ($attempt/30); is the rover on?"
    sleep 4
done
echo "[rover] gave up: check the rover's IP on its screen (~/.ssh/config HostName)"
exit 1
