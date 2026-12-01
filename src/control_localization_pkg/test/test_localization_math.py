"""Unit tests for the localization math (latency compensation, triangulation)."""
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy

from control_localization_pkg.localization import (
    Localization, compensate_detection, odom_pose_at, wrap_angle)


def observe(pose, marker):
    """Exact (dist, theta) of a field marker seen from pose."""
    dx, dy = np.asarray(marker, dtype=float) - pose[:2]
    return float(np.hypot(dx, dy)), float(wrap_angle(np.arctan2(dy, dx) - pose[2]))


def test_compensation_matches_direct_observation():
    marker = np.array([2.0, 1.0])
    then = np.array([0.0, 0.0, 0.3])
    now = np.array([0.4, -0.1, 0.9])     # drove and turned while the image travelled
    d, th = compensate_detection(*observe(then, marker), then, now)
    assert (d, th) == pytest.approx(observe(now, marker), abs=1e-9)


def test_compensation_is_frame_independent():
    # only the relative motion matters: shifting/rotating both poses changes nothing
    marker_rel = (1.5, 0.4)
    then, now = np.array([0.0, 0.0, 0.0]), np.array([0.2, 0.1, 0.2])
    a = compensate_detection(*marker_rel, then, now)
    shift = np.array([3.0, -2.0, 0.0])
    b = compensate_detection(*marker_rel, then + shift, now + shift)
    assert a == pytest.approx(b, abs=1e-9)


def test_odom_pose_at():
    history = deque((t, np.array([t, 0.0, 0.0])) for t in (1.0, 1.1, 1.2, 1.3))
    assert odom_pose_at(history, 1.16)[0] == pytest.approx(1.2)
    assert odom_pose_at(history, 0.5) is None
    assert odom_pose_at(history, 2.0) is None
    assert odom_pose_at(deque(), 1.0) is None


@pytest.fixture(scope="module")
def node():
    rclpy.init()
    n = Localization()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def detections_from(node, pose, keys, dist_noise=(0.0, 0.0)):
    out = []
    for key, noise in zip(keys, dist_noise):
        d, th = observe(pose, node.markers[key])
        family, marker_id = key.rsplit(":", 1)
        out.append(SimpleNamespace(family=family, id=int(marker_id), dist=d + noise, theta=th))
    return out


@pytest.mark.parametrize("pose", [
    np.array([0.0, 0.0, 0.5]),
    np.array([2.5, 1.0, -2.0]),
    np.array([-2.0, -1.5, 1.2]),
])
def test_triangulation_exact(node, pose):
    dets = detections_from(node, pose, ["tag36h11:3", "tag36h11:4"])
    fix = node._triangulate(dets)
    assert fix is not None
    assert fix[:2] == pytest.approx(pose[:2], abs=1e-6)
    assert wrap_angle(fix[2] - pose[2]) == pytest.approx(0.0, abs=1e-6)


def test_triangulation_clamps_small_miss(node):
    # robot between markers 3 and 4 is on their baseline (x = 1.52): noise makes the circles
    # miss by a few cm; before the fix the pair was thrown away
    pose = np.array([1.52, 0.0, 0.0])
    dets = detections_from(node, pose, ["tag36h11:3", "tag36h11:4"], dist_noise=(-0.04, -0.04))
    fix = node._triangulate(dets)
    assert fix is not None
    assert fix[:2] == pytest.approx(pose[:2], abs=0.1)


def test_triangulation_rejects_large_miss(node):
    pose = np.array([1.52, 0.0, 0.0])
    dets = detections_from(node, pose, ["tag36h11:3", "tag36h11:4"], dist_noise=(-1.0, -1.0))
    assert node._triangulate(dets) is None


def test_pan_ramp_is_rate_limited(node):
    node.pan_rate_deg_s = 40.0
    node.pan_cmd, node.pan_arrived = 0.0, 0.0
    sent = []
    node.camera_publisher.publish = lambda msg: sent.append(msg.position[0])
    node._send_camera(np.deg2rad(72.0))
    t = node.pan_ramp_time
    steps = 0
    while node.pan_arrived == float("inf") and steps < 200:
        t += 0.05
        node._ramp_camera(t)
        steps += 1
    assert sent[-1] == pytest.approx(np.deg2rad(72.0))
    assert np.max(np.abs(np.diff([0.0] + sent))) <= np.deg2rad(40.0) * 0.05 + 1e-9
    assert 1.7 <= t - (node.pan_ramp_time - 0.05 * steps) <= 1.9   # 72 deg / 40 deg/s = 1.8 s


# ---- pan-tilt view planner ----------------------------------------------------------------------
from control_localization_pkg.localization import MARKER_NORMALS, lidar_distance, plan_view  # noqa: E402

LOCK_MARKERS = {
    "tagStandard41h12:0": [-0.725, 0.000],
    "tagStandard41h12:1": [-1.495, -3.000],
    "tagStandard41h12:2": [-1.475, 3.000],
    "tagStandard41h12:3": [1.560, -3.000],
    "tagStandard41h12:4": [1.545, 3.000],
    "tagStandard41h12:5": [4.500, 0.000],
}
PLAN = dict(max_dist=4.0)


def test_view_complements_the_oak():
    # start (-3.8, 0) facing +x: marker 0 straight ahead (the OAK sees it); the pan-tilt looks at a
    # side marker (second bearing for the fix), not at the OAK's marker
    pan, keys, *_ = plan_view((-3.8, 0.0, 0.0), LOCK_MARKERS, MARKER_NORMALS, **PLAN)
    assert keys and "tagStandard41h12:0" not in keys
    assert abs(pan) > np.deg2rad(35.0)


def test_view_takes_two_new_markers_when_they_fit():
    # field centre facing +x: OAK sees 5; the pan-tilt fits 1+3 (or 2+4) in one image -> 3 markers
    pan, keys, best, *_ = plan_view((0.0, 0.0, 0.0), LOCK_MARKERS, MARKER_NORMALS, **PLAN)
    assert sorted(k[-1] for k in keys) in (["1", "3"], ["2", "4"])


def test_view_stays_when_already_best():
    pan, keys, best, *_ = plan_view((0.0, 0.0, 0.0), LOCK_MARKERS, MARKER_NORMALS, **PLAN)
    pan2, keys2, best2, cur2, cur_keys2 = plan_view((0.0, 0.0, 0.0), LOCK_MARKERS, MARKER_NORMALS,
                                                    current_pan=pan, **PLAN)
    assert pan2 == pan and best2 == cur2 and sorted(cur_keys2) == sorted(keys)


def test_view_leaves_out_skipped_markers():
    skip = {tuple(LOCK_MARKERS["tagStandard41h12:3"])}
    _, keys, *_ = plan_view((1.0, -1.5, 0.0), LOCK_MARKERS, MARKER_NORMALS, skip=skip, **PLAN)
    assert "tagStandard41h12:3" not in keys


def test_view_ignores_markers_seen_from_behind():
    _, keys, *_ = plan_view((0.5, 0.0, np.pi), {"t:0": [-0.751, 0.0]}, MARKER_NORMALS, **PLAN)
    assert keys == []   # marker 0 faces -x: from x = 0.5 we see its back


def _scan_with_box(target, lidar_x=0.04, inc_deg=0.5):
    """360 deg scan (angle_min -pi), only a 0.3 m wide box face around ``target`` (robot frame)."""
    n = int(360 / inc_deg)
    ranges = np.full(n, np.nan)
    tx, ty = target
    for i in range(n):
        a = -np.pi + i * np.deg2rad(inc_deg) + np.pi / 2           # robot-frame direction of ray i
        d = np.array([np.cos(a), np.sin(a)])
        phi = np.arctan2(ty, tx - lidar_x)
        r = np.hypot(tx - lidar_x, ty)
        if abs(wrap_angle(a - phi)) < np.arctan(0.15 / r):
            ranges[i] = r / np.cos(wrap_angle(a - phi))
    return ranges, -np.pi, np.deg2rad(inc_deg)


def test_lidar_distance_finds_the_box():
    target = (2.0, 0.6)
    ranges, a0, inc = _scan_with_box(target)
    true = np.hypot(*target)
    cam = 0.74 * true                      # a camera that measures 26 % short, right bearing
    d = lidar_distance(ranges, a0, inc, cam, np.arctan2(target[1], target[0]))
    assert d is not None and abs(d - true) < 0.02
    assert lidar_distance(ranges, a0, inc, cam, np.arctan2(target[1], target[0]) + 0.5) is None


def test_lidar_learns_the_camera_scale(node):
    node.lidar_learn = True
    # field 28 Nov: the OAK measured x0.90 of the lidar/tape distance
    target = (2.0, 0.6)
    ranges, a0, inc = _scan_with_box(target)
    true = np.hypot(*target)
    node.v_odom, node.w_gyro = 0.0, 0.0          # standing still: learning allowed
    for _ in range(40):
        node.scan = (node.now_seconds(), ranges, a0, inc)
        dist, used = node._lidar_correct("/detected_markers_oak", 0.90 * true, np.arctan2(target[1], target[0]))
    assert used and abs(dist - true) < 0.02
    assert abs(node.cam_scale["/detected_markers_oak"] - 1 / 0.90) < 0.02
    node.scan = None                       # no lidar: the learned scale still corrects the camera
    dist, used = node._lidar_correct("/detected_markers_oak", 0.90 * true, 0.0)
    assert not used and abs(dist - true) < 0.03


def test_lidar_does_not_learn_while_driving(node):
    target = (2.0, 0.6)
    ranges, a0, inc = _scan_with_box(target)
    node.v_odom = 0.3
    for _ in range(40):
        node.scan = (node.now_seconds(), ranges, a0, inc)
        node._lidar_correct("/detected_markers_pt", 0.90 * np.hypot(*target), np.arctan2(target[1], target[0]))
    assert "/detected_markers_pt" not in node.cam_scale
    node.v_odom = 0.0


# ---- fix gate: two markers almost in line with the robot --------------------------------------
from control_localization_pkg.localization import fix_chi2, rigid_fit  # noqa: E402


def test_rigid_fit_exact():
    pose = np.array([-1.27, 0.51, 0.3])
    marks = [(-0.725, 0.0), (4.500, 0.0)]
    obs = [(m, observe(pose, m)) for m in marks]
    assert np.allclose(rigid_fit(obs), pose, atol=1e-9)


def test_near_collinear_pair_gives_no_wrong_fix(node):
    # robot 0.51 m beside the line through markers 0 and 5; distance noise on the far marker
    pose = np.array([-1.27, 0.51, 0.0])
    d0, t0 = observe(pose, (-0.725, 0.0))
    d5, t5 = observe(pose, (4.500, 0.0))
    dets = [SimpleNamespace(family="tagStandard41h12", id=0, dist=d0, theta=t0),
            SimpleNamespace(family="tagStandard41h12", id=5, dist=d5 + 0.2, theta=t5)]
    fix = node._triangulate(dets)
    assert fix is not None
    assert np.hypot(fix[0] - pose[0], fix[1] - pose[1]) < 0.3
    assert abs(wrap_angle(fix[2] - pose[2])) < np.deg2rad(5)
    obs = [((-0.725, 0.0), (d0, t0)), ((4.500, 0.0), (d5 + 0.2, t5))]
    assert max(fix_chi2(fix, obs, 0.08, 0.035)) <= 9.21


from control_localization_pkg.localization import single_marker_fix  # noqa: E402


def test_single_marker_fix_recovers_pose():
    # robot at (3.17, 0.0) facing +x (field) looking at marker 5 (4.512, 0), which faces -x.
    # odom frame = field frame turned by 30 deg and shifted: the function must undo that.
    true = np.array([3.17, 0.0, 0.0])
    marker, normal = np.array([4.500, 0.0]), (-1.0, 0.0)
    phi, shift = np.deg2rad(30.0), np.array([-1.0, 2.0])
    rot = np.array([[np.cos(-phi), -np.sin(-phi)], [np.sin(-phi), np.cos(-phi)]])   # field -> odom
    to_odom = lambda p: rot @ p + shift
    pose_odom = (*to_odom(true[:2]), wrap_angle(true[2] - phi))
    rng = np.random.default_rng(0)
    points = [to_odom(marker) + rng.normal(0, 0.01, 2) for _ in range(8)]
    yaws = [wrap_angle(np.pi - phi + rng.normal(0, np.deg2rad(1.0))) for _ in range(8)]
    pose, dist, spread = single_marker_fix(marker, normal, points, yaws, pose_odom)
    assert abs(dist - 1.342) < 0.03
    assert np.hypot(pose[0] - true[0], pose[1] - true[1]) < 0.05


from control_localization_pkg.localization import joint_fix  # noqa: E402


def test_joint_fix_uses_both_markers():
    # 30 Nov goal corner right: the estimate was turned around marker 4 (3.5 deg, 17 cm); with 4 + 5 it comes back
    true = np.array([3.88, 1.28, np.deg2rad(8)])
    marks = [(1.50, 3.02), (4.50, 0.0)]
    obs = [(m, observe(true, m), (0.08, 0.035)) for m in marks]
    pose, sigma, chi2 = joint_fix((3.88, 1.12, np.deg2rad(4)), obs)
    assert np.hypot(pose[0] - true[0], pose[1] - true[1]) < 0.03
    assert abs(wrap_angle(pose[2] - true[2])) < np.deg2rad(1)
    assert sigma < 0.08 and chi2 < 1.0


def test_look_turns_to_two_markers_and_fixes_the_pose(node):
    # full look: agent LOOK -> marker 4 seen, pan-tilt turned to 5, both solved together -> "done 2"
    from std_msgs.msg import String
    true = np.array([2.72, 2.06, np.deg2rad(17)])
    node.markers = {"tagStandard41h12:4": np.array([1.50, 3.02]), "tagStandard41h12:5": np.array([4.50, 0.0])}
    node.state, node.P = np.array([2.84, 1.98, np.deg2rad(14)]), np.diag([0.01, 0.01, 0.01])
    node.odo, node.anchored, node.sweep_done, node.camera_auto = np.zeros(3), True, True, True
    node.scan, node.pan_cmd, node.pan_arrived = None, 0.0, float("-inf")
    clock = [1000.0]
    node.now_seconds = lambda: clock[0]
    sent, said = [], []
    node._send_camera = lambda pan: (sent.append(pan), setattr(node, "pan_arrived", clock[0] + 1.0))
    node.look_publisher = SimpleNamespace(publish=lambda m: said.append(m.data))
    node._agent_state_callback(String(data="LOOK"))

    def see(i):
        d, t = observe(true, tuple(node.markers[f"tagStandard41h12:{i}"]))
        node._collect_look("/detected_markers_pt", [SimpleNamespace(family="tagStandard41h12", id=i, dist=d, theta=t, lidar=False)])
    for _ in range(80):
        clock[0] += 0.1
        see(5 if sent else 4)
        node._look_step(clock[0])
        if said:
            break
    assert len(sent) == 1 and np.deg2rad(40) < sent[0] < np.deg2rad(90)     # marker 5 is on the right: pan positive
    assert said and said[0] == "done 2"
    assert np.hypot(*(node.state[:2] - true[:2])) < 0.04
    assert clock[0] - 1000.0 < 6.0
    node._agent_state_callback(String(data="CRUISE"))
    assert node.look is None
