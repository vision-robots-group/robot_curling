import json
from types import SimpleNamespace
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from robot_interfaces.msg import DetectionArray
import numpy as np
from typing import Optional, Tuple
from itertools import combinations
from collections import deque
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import String


DEFAULTS = {

    # Tag positions (front face of each box), team measurement (salvatore-edits). Keep equal to config.yaml

    "marker_map": json.dumps(
      {
      "tag36h11:0": [-0.735,  0.055],
      "tag36h11:1": [-1.545, -3.017],
      "tag36h11:2": [-1.555,  3.017],
      "tag36h11:3": [ 1.520, -3.020],
      "tag36h11:4": [ 1.500,  3.020],
      "tag36h11:5": [ 4.500,  0.000],

      "tagStandard41h12:0": [-0.735,  0.055],
      "tagStandard41h12:1": [-1.545, -3.017],
      "tagStandard41h12:2": [-1.555,  3.017],
      "tagStandard41h12:3": [ 1.520, -3.020],
      "tagStandard41h12:4": [ 1.500,  3.020],
      "tagStandard41h12:5": [ 4.500,  0.000]
      }),
    # One topic per camera (NOT the fused /detected_markers: marker_fusion re-publishes a camera's
    # last list each time the other camera sends one, so the EKF would use one measurement 2-3x)
    "detection_topics": ["/detected_markers_pt", "/detected_markers_oak"],
    "latency_buffer_s": 1.0,      # s; odometry history used to move a detection to the present
    "search_after_s": 8.0,        # s; no accepted marker for this long -> blind pan-tilt search (last resort;
                                  # before that the camera is aimed from the odometry pose)
    "min_bearing_sin": 0.05,
    "distance_sigma_m": 0.08,
    "bearing_sigma_rad": 0.035,
    "command_timeout_s": 0.5,
    "camera_auto": True,
    "camera_max_distance_m": 4.0,
    "camera_fov_deg": 120.0,
    "camera_tilt_deg": 0.0,
    # pan/tilt command topic: the rover's joint_state_publisher must list it in its
    # source_list, otherwise its 10 Hz zeros on /ugv/joint_states override every command
    "camera_cmd_topic": "/ugv/pt_cmd",
    # Start-up camera sweep: after the gyro calibration the pan-tilt camera visits these pan
    # angles, collects every marker it sees, and the first anchor is triangulated from all of them
    "calib_sweep": True,
    "calib_pan_deg": [-144.0, -72.0, 0.0, 72.0, 144.0],
    "calib_settle_s": 0.5,    # s; detections ignored after the camera ARRIVES at a pan angle (detector lag)
    "calib_dwell_s": 1.5,     # s; time spent at each pan angle after arriving (settle included)
    # Pan slew rate: commands are ramped in small steps at this rate instead of jumping, so the
    # servo does not whip/overshoot and frames are sharp when it arrives. <= 0: jump directly.
    "pan_rate_deg_s": 40.0,
    # Start-up sweep ends early once this many different markers were seen (and they give a fix);
    # the sweep visits the angles nearest-first from where the camera points (normally 0 = forward)
    "calib_early_markers": 2,
    "calib_min_frames": 3,        # ... each seen in at least this many frames (one frame can be an outlier)
    # A triangulated fix is only accepted if EVERY marker agrees with it (distance and bearing,
    # chi2 with distance_sigma_m / bearing_sigma_rad). Rejects e.g. a fix from two markers almost
    # in line with the robot, where the circle intersection is ill-conditioned.
    "fix_gate_chi2": 9.21,
    "fix_window_s": 0.5,          # s; re-anchoring combines the last detections of ALL cameras this recent
    # Start-up sweep found no marker pair: anchor from ONE close marker, using the direction the tag
    # faces (from the AprilTag pose, Detection.yaw) for the heading. The EKF refines it afterwards.
    "single_anchor": True,
    "single_max_dist_m": 2.5,     # m; only a marker this close (its orientation is reliable)
    "single_min_frames": 6,       # frames with a tag orientation
    "single_yaw_spread_deg": 6.0, # deg; max circular spread of those orientations
    "single_heading_sigma_deg": 6.0,  # deg; EKF heading uncertainty after a single-marker anchor
    "single_far_dist_m": 3.5,     # m; a whole look found nothing better: a single marker this far is accepted
    # Known start pose [x, y, heading_deg] (run_mac.sh --start): used only if a whole start-up look found
    # no usable marker; the robot then drives on odometry from it and the markers correct it later
    "start_pose": [0.0, 0.0, 0.0],
    "use_start_pose": False,
    # Pan-tilt aiming while anchored (plan_view): from the pose estimate, point the camera where 3
    # markers are seen by both cameras together, 2 of them in the pan-tilt, the CLOSEST ones.
    # The camera then STAYS there (sharp frames); it moves only when the current view shows no
    # marker for aim_hold_s, or another view is clearly better (aim_switch_gain) after aim_min_hold_s.
    "aim_camera_topic": "/detected_markers_pt",  # detections of the pan-tilt camera
    "aim_period_s": 0.25,         # s; how often the view is re-evaluated (it only moves when needed)
    "aim_min_hold_s": 2.5,        # s; keep a view at least this long before switching to a better one
    "aim_switch_gain": 3.0,       # value units (plan_view): a better view must beat the current by this
    "aim_hold_s": 1.0,            # s; current view has no marker this long -> re-aim at once
    "aim_min_move_deg": 8.0,      # deg; smaller corrections are not worth the blur
    "aim_max_dist_m": 3.0,        # m; pan-tilt markers: this close ...
    "aim_max_incidence_deg": 65.0,  # ... and seen at most this far from straight on
    "pt_half_fov_deg": 45.0,      # deg; usable half image of the pan-tilt (tags not at the very edge)
    "oak_half_fov_deg": 32.0,     # deg; the OAK's usable half image (fixed, forward)
    "oak_max_dist_m": 5.0,
    "aim_lookahead_s": 0.5,       # s; aim where the robot will be
    "aim_pan_limit_deg": 150.0,   # deg; |pan| limit of the aim commands
    "aim_skip_after_s": 2.0,      # s; a marker in view that the pan-tilt does not detect this long ...
    "aim_skip_s": 4.0,            # s; ... is left out of the planning this long (too blurred/far/oblique)
    # Lidar distance check: the tags are on 0.30 m boxes the lidar sees. For every detection the lidar
    # range in that direction is looked up; if it agrees roughly, the lidar distance (cm-accurate) is
    # used, and the ratio lidar/camera is learned per camera and applies to all its distances.
    "scan_topic": "/scan",
    "lidar_check": True,
    "lidar_x": 0.04,              # m; lidar in front of base_link (URDF)
    "lidar_yaw_deg": 90.0,        # deg; scan angle 0 points to robot +90 deg (URDF)
    "lidar_window_deg": 2.0,      # deg; +- window around the tag direction
    "lidar_agree_frac": 0.25,     # camera vs lidar within this fraction of the lidar: same object -> learn the ratio
    "lidar_learn_max_dist_m": 3.0,  # m; learn only from markers this close (the box covers several lidar rays) ...
    "lidar_learn_max_speed": 0.05,  # m/s; ... while the robot (almost) stands still (no timing errors)
    "lidar_use_frac": 0.12,       # after the camera scale: within this (or 0.15 m) -> use the lidar distance
    "lidar_sigma_m": 0.05,        # m; distance noise of a lidar-confirmed marker
    "lidar_scale_min_n": 20,      # samples before a camera's distance scale is applied
    "status_topic": "/localization/status",   # String: TRIANGULATION / ONE_MARKER / ODOM_ONLY / NOT_ANCHORED
    "odom_topic": "/odom",
    "imu_topic": "/imu/data_raw",
    "calib_time": 3.0,        # s; gyroscope bias estimation
    "odom_turn_scale": 0.42,  # frozen gyro: turn rate = this x /odom angular.z (skid-steer over-reports, bags: x2.4)
    "odom_max_age": 0.5,      # s; message older than this => lost
    # EKF process noise (prediction)
    "odom_noise_frac": 0.10,      # std of travelled distance as a fraction of the distance (wheel slip)
    "pos_process_sigma": 0.03,    # m/sqrt(s); slow position diffusion (lateral slip, unmodelled motion)
    "gyro_noise_sigma": 0.02,     # rad/sqrt(s); heading random walk from gyro noise / bias drift
    # EKF initial uncertainty (set at the anchoring triangulation)
    "init_pos_sigma": 0.15,       # m
    "init_heading_sigma": 0.15,   # rad
    # EKF measurement gating
    "gate_chi2": 9.21,            # Mahalanobis^2 threshold per marker (chi2, 2 dof, 99%)
    "min_pos_sigma": 0.03,        # m; the EKF is never more certain than this (map / camera errors do not average out)
    "min_heading_sigma_deg": 1.0,
    "pan_start_wait_s": 2.0,      # s; the pan-tilt may be anywhere at the start (last run): time to reach the first angle
    "pan_agree_deg": 6.0,         # deg; pan-tilt vs OAK on the same marker: more = the servo is not where it was told
                                  # to be (bags: up to 10 s late), its frame is dropped
    "reanchor_max_turn_deg": 15.0,  # deg; markers of the pan-tilt alone may not turn the heading more than this
    # Look (agent standing still, /agent/state LOOK): the pan-tilt visits the markers around, one after the
    # other, until 2+ different ones (both cameras together) fix the pose; all of them are solved together
    "look_rate_deg_s": 80.0,      # deg/s; pan speed while looking (nothing is used while it moves)
    "look_frames": 6,             # sharp frames per marker
    "pan_settle_s": 0.4,          # s; pan-tilt detections are not used for the pose this soon after it arrived
    "ekf_period_s": 0.1,
    "look_dwell_s": 2.0,          # s; at most this long at one angle without the marker
    "look_max_dist_m": 4.2,
    "look_max_incidence_deg": 70.0,
    "look_sigma_m": 0.06,         # m; good enough: position sigma of the joint solution
    "look_max_shift_m": 0.8,      # m; a look that moves the pose more than this is not believed
    "look_topic": "/localization/look",   # String: "done N" (N markers) ends the agent's look
    "lidar_learn": False,         # learn a distance scale per camera from the lidar (field 30 Nov: it learned x1.06 at
                                  # an oblique box and moved the rover 8 cm; the cameras are calibrated now)
    "lidar_max_turn": 0.3,        # rad/s; turning faster than this: no lidar distances (wrong direction)
    "agent_state_topic": "/agent/state",   # String: DONE -> the pan-tilt goes to 0 and stays there
    "max_rejects": 5,             # consecutive frames with every marker gated out -> re-anchor by triangulation
}


# Outer edges of the field lines, in meters; (0,0) is field center. The side boxes (ids 1-4) and
# the goal box (id 5) stand just outside the field: their tag face touches the outer edge of the line.
# No box on the -x end: mirrored from +x.
FIELD_BOUNDS = (-4.5, 4.5, -3.0, 3.0)

TARGETS = {
    "penalty_mark": (3.180, 0.000),
    "goal_corner_right": (3.880, 1.090),
    "goal_corner_left": (3.880, -1.110),
    "penalty_corner_right": (2.840, 2.015),
    "penalty_corner_left": (2.840, -1.985),
}

def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def stamp_seconds(stamp):
    """builtin_interfaces/Time -> float seconds (0.0 if unset)."""
    return stamp.sec + stamp.nanosec * 1e-9


def compensate_detection(dist, theta, pose_then, pose_now):
    """Re-express a (dist, theta) measured at pose_then as seen from pose_now.

    Only the relative motion between the two poses matters, so both may be in any common frame
    (e.g. pure odometry). Removes the error of applying a delayed image to the current pose.
    """
    xt, yt, ht = pose_then
    xn, yn, hn = pose_now
    px = xt + dist * np.cos(ht + theta)
    py = yt + dist * np.sin(ht + theta)
    dx, dy = px - xn, py - yn
    return float(np.hypot(dx, dy)), float(wrap_angle(np.arctan2(dy, dx) - hn))


def odom_pose_at(history, t):
    """Pose in ``history`` (deque of (time, pose), time ascending) closest to time t, or None."""
    # imu and odom stamps interleave, so allow a little slack at both ends
    if not history or t < history[0][0] - 0.02 or t > history[-1][0] + 0.02:
        return None
    return min(history, key=lambda item: abs(item[0] - t))[1]


# ---------------------------------------------------------------------------
# Extended Kalman filter, state s = [x, y, heading] in the field frame.
# Pure functions (no ROS) so they can be tested on their own.
# ---------------------------------------------------------------------------

def ekf_predict_translation(state, P, ds, var_ds, q_pos):
    """Motion step: drive ds metres along the current heading.

    f(s) = [x + ds cos h, y + ds sin h, h]
    F = df/ds = [[1, 0, -ds sin h], [0, 1, ds cos h], [0, 0, 1]]
    Q = var_ds * g g^T (error along the heading) + q_pos * I_xy (slow diffusion)
    """
    x, y, h = state
    c, s = np.cos(h), np.sin(h)
    new_state = np.array([x + ds * c, y + ds * s, h])
    F = np.array([[1.0, 0.0, -ds * s],
                  [0.0, 1.0,  ds * c],
                  [0.0, 0.0,  1.0]])
    g = np.array([c, s, 0.0])
    Q = var_ds * np.outer(g, g) + np.diag([q_pos, q_pos, 0.0])
    return new_state, F @ P @ F.T + Q


def ekf_predict_rotation(state, P, dtheta, var_theta):
    """Motion step: rotate by dtheta (gyro). F = I, Q only on the heading."""
    new_state = np.array(state, dtype=float)
    new_state[2] = wrap_angle(new_state[2] + dtheta)
    P = P.copy()
    P[2, 2] += var_theta
    return new_state, P


def range_bearing_model(state, marker):
    """Predicted [distance, bearing] to a marker and the Jacobian H = dh/ds."""
    dx, dy = np.asarray(marker, dtype=float) - state[:2]
    q = dx * dx + dy * dy
    r = np.sqrt(q)
    z_hat = np.array([r, wrap_angle(np.arctan2(dy, dx) - state[2])])
    H = np.array([[-dx / r, -dy / r,  0.0],
                  [ dy / q, -dx / q, -1.0]])
    return z_hat, H


def ekf_update(state, P, z, marker, R, gate_chi2):
    """Range-bearing update with one marker.

    Returns (state, P, d2, accepted): d2 is the squared Mahalanobis distance of the
    innovation; the update is skipped (accepted=False) if d2 > gate_chi2.
    """
    if np.hypot(*(np.asarray(marker) - state[:2])) < 1e-3:
        return state, P, float("inf"), False  # on top of the marker: model undefined

    z_hat, H = range_bearing_model(state, marker)
    nu = np.asarray(z, dtype=float) - z_hat
    nu[1] = wrap_angle(nu[1])

    S = H @ P @ H.T + R
    d2 = float(nu @ np.linalg.solve(S, nu))
    if d2 > gate_chi2:
        return state, P, d2, False

    K = P @ H.T @ np.linalg.inv(S)
    new_state = state + K @ nu
    new_state[2] = wrap_angle(new_state[2])

    # Joseph form keeps P symmetric positive definite despite rounding
    I_KH = np.eye(3) - K @ H
    P = I_KH @ P @ I_KH.T + K @ R @ K.T
    return new_state, 0.5 * (P + P.T), d2, True


# marker normals in field coordinates, keyed by physical marker ID.
MARKER_NORMALS = {
    "0": (-1.0, 0.0),
    "1": (0.0, 1.0),
    "2": (0.0, -1.0),
    "3": (0.0, 1.0),
    "4": (0.0, -1.0),
    "5": (-1.0, 0.0),
}


def sweep_detections(samples, pose):
    """Marker sightings collected during the start-up sweep, as detections relative to ``pose``.

    samples: {marker_key: [(x, y), ...]} marker positions in the odom frame, one per frame in which
    the marker was seen. Storing them in the odom frame keeps them valid if the robot moves during
    the sweep. The median of each list is turned back into (dist, theta) from ``pose``
    (the current odom-frame pose), so a triangulation of the result gives the current pose.
    """
    x, y, heading = pose
    detections = []
    for key, points in sorted(samples.items()):
        if not points:
            continue
        px, py = np.median(np.asarray(points, dtype=float), axis=0)
        dx, dy = px - x, py - y
        family, marker_id = key.rsplit(":", 1)
        detections.append(SimpleNamespace(
            family=family, id=int(marker_id), dist=float(np.hypot(dx, dy)),
            theta=float(wrap_angle(np.arctan2(dy, dx) - heading))))
    return detections


def rigid_fit(observations):
    """Pose (x, y, heading) that best maps the measured marker points onto the map (2-D Kabsch).

    observations: [((map_x, map_y), (dist, theta)), ...], 2 or more. Uses distance AND bearing,
    so it is well conditioned also when the robot is (almost) in line with two markers.
    """
    if len(observations) < 2:
        return None
    measured = np.array([[d * np.cos(t), d * np.sin(t)] for _, (d, t) in observations])
    mapped = np.array([m for m, _ in observations], dtype=float)
    a, b = measured - measured.mean(0), mapped - mapped.mean(0)
    heading = float(np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()))
    c, s = np.cos(heading), np.sin(heading)
    x, y = mapped.mean(0) - np.array([[c, -s], [s, c]]) @ measured.mean(0)
    return float(x), float(y), heading


def distance_sigma(sigma, dist):
    """Expected error of a camera distance: sigma close by, + 3 % of the distance (small tags far away)."""
    return float(np.hypot(sigma, 0.03 * dist))


def fix_chi2(pose, observations, sigma_d, bearing_sigma):
    """Per marker chi2 of a pose against (map point, (dist, theta)) observations."""
    x, y, heading = pose
    out = []
    for (mx, my), (dist, theta) in observations:
        dx, dy = mx - x, my - y
        e_d = (np.hypot(dx, dy) - dist) / distance_sigma(sigma_d, dist)
        e_b = wrap_angle(np.arctan2(dy, dx) - heading - theta) / bearing_sigma
        out.append(float(e_d ** 2 + e_b ** 2))
    return out


def joint_fix(prior, observations, prior_sigma=(0.4, 0.4, 0.25), iterations=8):
    """Robot pose from several markers seen while STANDING STILL (least squares, weak prior).

    prior: (x, y, heading) start; observations: [((mx, my), (dist, theta), (sd, st))]
    Returns (pose, sigma of the position in m, worst chi2 of a marker) or None."""
    prior = np.asarray(prior, dtype=float)
    pose = prior.copy()
    W0 = np.diag(1.0 / np.asarray(prior_sigma) ** 2)
    H = W0
    for _ in range(iterations):
        H = W0.copy()
        g = W0 @ np.array([pose[0] - prior[0], pose[1] - prior[1], wrap_angle(pose[2] - prior[2])])
        for (mx, my), (dist, theta), (sd, st) in observations:
            dx, dy = mx - pose[0], my - pose[1]
            q = max(float(np.hypot(dx, dy)), 1e-3)
            J = np.array([[-dx / q, -dy / q, 0.0], [dy / q ** 2, -dx / q ** 2, -1.0]])
            r = np.array([q - dist, wrap_angle(np.arctan2(dy, dx) - pose[2] - theta)])
            W = np.diag([1 / sd ** 2, 1 / st ** 2])
            H += J.T @ W @ J
            g += J.T @ W @ r
        pose = pose - np.linalg.solve(H, g)
    chi2 = 0.0
    for (mx, my), (dist, theta), (sd, st) in observations:
        dx, dy = mx - pose[0], my - pose[1]
        chi2 = max(chi2, ((np.hypot(dx, dy) - dist) / sd) ** 2
                   + (wrap_angle(np.arctan2(dy, dx) - pose[2] - theta) / st) ** 2)
    pose[2] = wrap_angle(pose[2])
    C = np.linalg.inv(H)
    return pose, float(np.sqrt(np.max(np.linalg.eigvalsh(C[:2, :2])))), float(chi2)


def single_marker_fix(marker, normal, points, yaws, pose):
    """Robot pose in the field from ONE marker seen in several frames.

    marker: field position of the tag; normal: direction it faces in the field;
    points: tag positions in the odom frame (one per frame); yaws: direction the tag faces in the
    odom frame (one per frame); pose: current odom-frame pose (x, y, heading).
    The odom->field rotation is (field normal angle - tag facing in odom); the tag's odom position
    then maps onto its field position. Returns ((x, y, heading), distance to the tag, yaw spread
    in deg) or None.
    """
    yaws = np.asarray(yaws, dtype=float)
    if len(yaws) == 0 or len(points) == 0:
        return None
    # close, frontal tags: AprilTag's orientation is ambiguous, some frames flip by 10-20 deg.
    # Keep the frames within 10 deg of the circular median (at least 60 % of them).
    med = min(yaws, key=lambda a: np.sum(np.abs(wrap_angle(yaws - a))))
    inliers = yaws[np.abs(wrap_angle(yaws - med)) <= np.deg2rad(10.0)]
    if len(inliers) < 0.6 * len(yaws):
        return None
    yaws = inliers
    c, s = np.mean(np.cos(yaws)), np.mean(np.sin(yaws))
    r = float(np.hypot(c, s))
    if r < 1e-6:
        return None
    spread = float(np.degrees(np.sqrt(max(0.0, -2.0 * np.log(min(r, 1.0))))))   # circular std
    phi = float(wrap_angle(np.arctan2(normal[1], normal[0]) - np.arctan2(s, c)))
    p_odom = np.median(np.asarray(points, dtype=float), axis=0)
    x, y, heading = pose
    rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    xy = np.asarray(marker, dtype=float) + rot @ (np.array([x, y]) - p_odom)
    return ((float(xy[0]), float(xy[1]), float(wrap_angle(heading + phi))),
            float(np.hypot(*(np.array([x, y]) - p_odom))), spread)


def plan_view(pose, markers, marker_normals, current_pan=0.0, skip=(), pt_half_fov_deg=45.0,
              oak_half_fov_deg=32.0, oak_max_dist=5.0, max_dist=3.0, max_incidence_deg=55.0,
              pan_limit_deg=150.0, step_deg=5.0):
    """Where to point the pan-tilt, from the current pose estimate (no searching).

    Goal: 3 different markers for the two cameras together, 2 of them in the pan-tilt image,
    the CLOSEST ones (reliable detections), near the image centre. A view's value:
        10 x different markers of both cameras together (max 3)
      +  4 x markers in the pan-tilt image (max 2; one may be one the OAK also sees)
      -      their distances in m (closer = better)
      -  2 x how far off-centre they are (0 = centre, 1 = image edge)
    Pan-tilt markers: facing the robot (incidence <= max_incidence_deg), within max_dist, not in
    ``skip`` (spots the pan-tilt recently failed to detect). OAK: fixed forward camera.
    Pan convention as before: camera bearing = robot bearing + pan.
    Returns (best_pan, best_keys, best_value, current_value, current_keys) or None.
    """
    if pose is None:
        return None
    x, y, heading = pose
    pt_obs, oak, spots = [], set(), set()
    for key, point in sorted(markers.items()):
        point = np.asarray(point, dtype=float)
        if tuple(point) in spots:
            continue
        spots.add(tuple(point))
        delta = point - np.array([x, y])
        dist = float(np.linalg.norm(delta))
        if dist < 0.3:
            continue
        normal = (marker_normals or {}).get(key.rsplit(":", 1)[-1])
        incidence = 0.0
        if normal is not None:
            cos_inc = float(np.dot(-delta, normal) / (dist * np.linalg.norm(normal)))
            if cos_inc <= 0.05:
                continue   # the tag faces away / edge-on
            incidence = float(np.degrees(np.arccos(min(1.0, cos_inc))))
        bearing = float(wrap_angle(np.arctan2(delta[1], delta[0]) - heading))
        if abs(bearing) <= np.deg2rad(oak_half_fov_deg) and dist <= oak_max_dist and incidence <= 70.0:
            oak.add(key)
        if dist <= max_dist and incidence <= max_incidence_deg and tuple(point) not in skip:
            pt_obs.append((key, bearing, dist))
    half = np.deg2rad(pt_half_fov_deg)

    def value(pan):
        inview = sorted((d, k, abs(wrap_angle(b + pan))) for k, b, d in pt_obs
                        if abs(wrap_angle(b + pan)) <= half)[:2]
        keys = [k for _, k, _ in inview]
        total = min(len(oak | set(keys)), 3)
        v = 10.0 * total + 4.0 * len(keys) - sum(d for d, _, _ in inview) \
            - 2.0 * sum(c / half for _, _, c in inview)
        return v, keys

    limit = np.deg2rad(pan_limit_deg)
    pans = list(np.arange(-limit, limit + 1e-9, np.deg2rad(step_deg)))
    cur_v, cur_keys = value(current_pan)
    best = (cur_v, 0.0, current_pan, cur_keys)
    for pan in pans:
        v, keys = value(pan)
        cand = (v, -abs(pan - current_pan), float(pan), keys)
        if cand[:2] > best[:2]:
            best = cand
    return best[2], best[3], best[0], cur_v, cur_keys


def lidar_distance(ranges, angle_min, angle_increment, dist, theta, lidar_x=0.04,
                   lidar_yaw=np.pi / 2, half_window_deg=2.0, max_spread=0.10):
    """Distance robot centre -> surface that the lidar measures in the direction of a camera
    detection (dist, theta: robot frame), or None (no consistent return there).

    The tags are on 0.30 m boxes: the lidar plane (~15 cm) hits the box face the tag is on, so
    this is an independent distance to the tag (cm-accurate). ranges: numpy array, invalid = nan.
    The lidar sits lidar_x in front of base_link, scan angle 0 = robot +lidar_yaw (URDF: +90 deg).
    """
    n = len(ranges)
    if n == 0 or angle_increment == 0:
        return None
    px, py = dist * np.cos(theta), dist * np.sin(theta)
    phi = float(np.arctan2(py, px - lidar_x))                      # direction seen from the lidar
    a = float(wrap_angle(phi - lidar_yaw - angle_min))
    if a < 0:
        a += 2 * np.pi
    centre = int(round(a / abs(angle_increment)))
    w = max(1, int(round(np.deg2rad(half_window_deg) / abs(angle_increment))))
    idx = np.arange(centre - w, centre + w + 1)
    if abs(angle_increment) * n < 2 * np.pi - 0.1:                  # not a full circle: no wrapping
        idx = idx[(idx >= 0) & (idx < n)]
    r = ranges[idx % n]
    r = r[np.isfinite(r) & (r > 0.05)]
    if len(r) < max(2, 0.5 * len(idx)):
        return None
    med = float(np.median(r))
    if np.mean(np.abs(r - med) <= max_spread) < 0.6:                 # not one surface there
        return None
    return float(np.hypot(lidar_x + med * np.cos(phi), med * np.sin(phi)))


class Localization(Node):
    def __init__(self):
        super().__init__("localization")

        for name, default in DEFAULTS.items():
            setattr(self, name, self.declare_parameter(name, default).value)

        self.markers = {
            key: np.asarray(xy, dtype=float)
            for key, xy in json.loads(self.marker_map).items()
        }

        self.state = None         # EKF mean [x, y, heading]; odom frame until anchored, field frame after
        self.P = None             # EKF covariance (3x3)
        self.anchored = False     # True after the first marker fix
        self.last_fix = None
        self.rejects = 0
        self.ekf_used = {}        # (camera topic, marker spot) -> last EKF update tried
        self.look = None          # current look: dict(start, samples, tried, spot)
        self.look_rate = False    # fast pan while looking
        self.agent_done = False   # the agent is parked: pan-tilt to 0, no more aiming
        self.pan_distrust = float("-inf")   # last time the pan-tilt disagreed with the OAK

        self.odom_stamp = None    # receive times (staleness check)
        self.imu_stamp = None
        self.odom_msg_t = None    # sensor stamps in s (integration dt)
        self.imu_msg_t = None
        # Pure dead reckoning (never corrected by markers) and its recent history, keyed by sensor
        # stamp: gives the robot's motion between an image's capture time and now.
        self.odo = np.zeros(3)
        self.odo_history = deque()
        self.search_index = None       # pan-tilt search pattern (index into calib_pan_deg)
        self.search_step_start = None
        self.calib_start = None
        self.gyro = []
        self.bias = None

        self.camera_publisher = self.create_publisher(JointState, self.camera_cmd_topic, 10)
        self.camera_last_update = float("-inf")
        self.camera_last_pan = None       # pan TARGET (where the camera is going)
        self.pan_cmd = None               # pan actually commanded now (ramps towards the target); None = unknown
                                          # (the servo is where the LAST run left it: the first command is always sent)
        self.pan_arrived = float("-inf")  # time the ramp reached the target; inf while moving
        self.pan_ramp_time = None
        self.search_dir = 1
        # start-up sweep state
        self.sweep_done = not self.calib_sweep or len(self.calib_pan_deg) == 0
        self.sweep_index = None       # index into calib_pan_deg; None = not started
        self.sweep_step_start = None
        self.sweep_samples = {}       # marker key -> [(x, y) in the odom frame]
        self.sweep_spots = {}         # physical spot -> marker key (both tag families on one box count once)
        self.gyro_last = None         # last raw gyro z
        self.gyro_change_t = None     # sensor time the raw gyro value last changed
        self.turn_since = None        # wheels turning since (frozen-gyro check)
        self.gyro_frozen = False      # the rover's IMU repeats one value: turning from the odometry instead
        self.aim_skip = {}            # marker spot -> time until which the lock skips it (not detected)
        self.aim_fails = {}           # marker spot -> times in a row the pan-tilt failed to detect it (skip doubles)
        self.glimpse_hold = False     # the camera stopped on a marker glimpsed while moving: hold it
        self.search_hold_until = float("-inf")
        self.sweep_yaws = {}          # marker key -> [direction the tag faces, odom frame] (single-marker anchor)
        self.sweep_order = []         # pan angles (deg) of the current sweep, nearest-first
        self.recent = {}              # topic -> (receive time, odo pose then, [detections]) for re-anchoring
        self.view_keys = []           # markers the pan-tilt should see in its current view (plan_view)
        self.scan = None              # (receive time, ranges with nan, angle_min, angle_increment)
        self.lidar_ratio = {}         # camera topic -> deque of lidar/camera distance ratios
        self.cam_scale = {}           # camera topic -> learned distance scale (applied)
        self.used = {}                # marker spot -> (time, camera topic, lidar used): EKF-accepted
        self.mode = None              # shown localization mode (status topic / log)
        self.mode_next = (None, 0.0)  # candidate mode and since when (a change must last 1 s)
        self.status_t = float("-inf")
        self.aim_seen = {}            # marker spot (x, y) -> last time the pan-tilt camera detected it
        self.v_odom = 0.0             # m/s, last wheel speed (lookahead)
        self.w_gyro = 0.0             # rad/s, last bias-corrected yaw rate (lookahead)
        # markers the pan-tilt saw in frames taken WHILE MOVING (not used for the pose): stop the camera there
        self.create_subscription(DetectionArray, self.aim_camera_topic + "_moving", self._glimpse_callback, 10)
        self.create_subscription(String, self.agent_state_topic, self._agent_state_callback, 10)
        for topic in self.detection_topics:
            self.create_subscription(DetectionArray, topic,
                                     lambda msg, t=topic: self._marker_detection_callback(msg, t), 10)
        self.create_subscription(Odometry, self.odom_topic, self._odom_callback, 10)
        self.create_subscription(Imu, self.imu_topic, self._imu_callback, 50)
        if self.lidar_check:
            self.create_subscription(LaserScan, self.scan_topic, self._scan_callback, 10)
        self.look_publisher = self.create_publisher(String, self.look_topic, 10)
        self.status_publisher = self.create_publisher(String, self.status_topic, 10)
        self.pose_publisher = self.create_publisher(PoseStamped, "/field_pose", 10)
        self.pose_cov_publisher = self.create_publisher(PoseWithCovarianceStamped, "/field_pose_cov", 10)
        self.timer = self.create_timer(0.05, self._tick)

        if not self.markers:
            self.get_logger().warning( "marker_map is empty: enter surveyed field coordinates." )
            
    def now_seconds(self):
        return self.get_clock().now().nanoseconds * 1e-9

    @property
    def pose(self):
        """(x, y, heading) tuple of the EKF mean, or None before odometry starts."""
        if self.state is None:
            return None
        return tuple(float(v) for v in self.state)

    @staticmethod
    def marker_key(detection):
        return f"{detection.family}:{detection.id}"

    def _agent_state_callback(self, msg):
        """Parked (DONE): the pan-tilt looks forward and stays still; it is also where the next run starts."""
        done = msg.data.startswith("DONE")
        if done and not self.agent_done and self.camera_auto:
            self.get_logger().info("Agent DONE: pan-tilt to 0, no more aiming.")
            self._send_camera(0.0)
        self.agent_done = done
        looking = msg.data.startswith("LOOK") and self.anchored and self.sweep_done
        if looking and self.look is None:
            self.look = dict(start=self.now_seconds(), samples={}, tried=set(), key=None, fixed=False)
        elif not looking and self.look is not None:
            self.look = None
            self.camera_last_update = float("-inf")

    def _collect_look(self, topic, detections):
        """Sightings of this look, per marker, as points in the dead-reckoning frame (standing still)."""
        now = self.now_seconds()
        if self.look["fixed"] or now - self.look["start"] < 0.8:
            return
        if topic == self.aim_camera_topic and now - self.pan_arrived < 0.35:
            return
        x, y, h = self.odo
        for d in detections:
            self.look["samples"].setdefault(self.marker_key(d), []).append(
                (x + d.dist * np.cos(h + d.theta), y + d.dist * np.sin(h + d.theta), d.lidar))

    def _look_spots(self):
        """{spot: points} of the markers seen well enough in this look: enough frames that agree."""
        spots = {}
        for key, pts in self.look["samples"].items():
            spots.setdefault(tuple(self.markers[key]), []).extend(pts)
        out = {}
        for spot, pts in spots.items():
            a = np.array([p[:2] for p in pts[-30:]])
            if len(a) >= self.look_frames and np.max(np.median(np.abs(a - np.median(a, axis=0)), axis=0)) < 0.06:
                out[spot] = pts[-30:]
        return out

    def _look_solve(self):
        """Pose from all markers of this look together, or None (fewer than 2 / they disagree / weak)."""
        spots = self._look_spots()
        if len(spots) < 2:
            return None
        ox, oy, oh = self.odo
        obs = []
        for spot, pts in spots.items():
            px, py = np.median(np.array([p[:2] for p in pts]), axis=0)
            dx, dy = px - ox, py - oy
            dist = float(np.hypot(dx, dy))
            lidar = sum(p[2] for p in pts) > len(pts) / 2
            obs.append((spot, (dist, float(wrap_angle(np.arctan2(dy, dx) - oh))),
                        (self.lidar_sigma_m if lidar else distance_sigma(0.04, dist), self.bearing_sigma_rad)))
        pose, sigma, chi2 = joint_fix(self.state, obs)
        shift = float(np.hypot(pose[0] - self.state[0], pose[1] - self.state[1]))
        if sigma > self.look_sigma_m or chi2 > self.fix_gate_chi2 or shift > self.look_max_shift_m:
            self.get_logger().info(
                f"Look: {len(spots)} markers, not used yet (sigma {sigma * 100:.0f} cm, chi2 {chi2:.1f}, "
                f"shift {shift * 100:.0f} cm)", throttle_duration_sec=1.0)
            return None
        return pose, sigma, shift, spots

    def _look_step(self, now):
        """The agent stands still: turn the pan-tilt to the markers around until the pose is fixed by 2+."""
        look = self.look
        if look["fixed"]:
            self.look_publisher.publish(String(data=f"done {look['fixed']}"))
            return
        solved = self._look_solve()
        if solved is not None:
            pose, sigma, shift, spots = solved
            turn = float(np.degrees(wrap_angle(pose[2] - self.state[2])))
            self.state = np.array(pose)
            self.P = np.diag([max(sigma, 0.04) ** 2, max(sigma, 0.04) ** 2, np.deg2rad(1.5) ** 2])
            self.last_fix, self.rejects, look["fixed"] = now, 0, len(spots)
            self.get_logger().info(
                f"Look: pose from {len(spots)} markers (#{', #'.join(sorted(self._spot_id(s) for s in spots))}) together: "
                f"x={pose[0]:.2f}, y={pose[1]:.2f}, heading={np.degrees(pose[2]):.1f} deg "
                f"(moved {shift * 100:.0f} cm, {turn:+.1f} deg; sigma {sigma * 100:.0f} cm)")
            return
        if not self.camera_auto:
            if now - look["start"] > 2.0:
                look["fixed"] = -1
            return
        if self.pan_arrived == float("inf"):
            return                                     # slewing
        seen = self._look_spots()
        if look["key"] is not None:
            spot = look["key"]
            if spot not in seen and now - self.pan_arrived < self.look_dwell_s:
                return                                 # give this marker its time
            look["tried"].add(spot)
        elif now - look["start"] < 1.3:
            return                                     # first: what the cameras see from here anyway
        x, y, h = self.state
        hidden = self._occluded(x, y, h, now)
        best = None
        current = self.pan_cmd or 0.0
        for key, point in self.markers.items():
            spot = tuple(point)
            if spot in seen or spot in look["tried"] or spot in hidden:
                continue
            delta = np.array([spot[0] - x, spot[1] - y])
            dist = float(np.linalg.norm(delta))
            normal = MARKER_NORMALS.get(key.rsplit(":", 1)[-1])
            cosi = 1.0 if normal is None or dist < 0.3 else float(np.dot(-delta, normal) / dist)
            if not 0.4 < dist <= self.look_max_dist_m or cosi < np.cos(np.deg2rad(self.look_max_incidence_deg)):
                continue
            pan = -float(wrap_angle(np.arctan2(delta[1], delta[0]) - h))
            if abs(pan) > np.deg2rad(self.aim_pan_limit_deg + 25.0):
                continue
            limit = np.deg2rad(self.aim_pan_limit_deg)
            pan = float(np.clip(pan, -limit, limit))
            cost = dist + abs(pan - current) / np.deg2rad(60.0)
            if best is None or cost < best[0]:
                best = (cost, pan, spot, key)
        if best is None:
            look["fixed"] = -1          # nothing more to see from here
            self.get_logger().info(f"Look: {len(seen)} marker(s) in reach from here, no joint fix.")
            return
        look["key"] = best[2]
        self.view_keys = [best[3]]
        self.get_logger().info(f"Look: pan-tilt -> {np.degrees(best[1]):+.0f} deg for {best[3]} "
                               f"(have {', '.join('#' + self._spot_id(s) for s in seen) or 'none'})")
        self._send_camera(best[1])

    def _pan_misplaced(self, topic, detections):
        """True if the pan-tilt sees a marker somewhere else than the OAK does (fixed to the body, at most
        0.5 s ago): the servo is not where it was commanded, every bearing of this frame is wrong."""
        if topic != self.aim_camera_topic:
            return False
        now, odo_now = self.now_seconds(), self.odo.copy()
        for other, (t, odo_then, dets) in self.recent.items():
            if other == topic or now - t > 0.5:
                continue
            seen = {tuple(self.markers[self.marker_key(d)]): d for d in dets}
            for d in detections:
                o = seen.get(tuple(self.markers[self.marker_key(d)]))
                if o is None:
                    continue
                _, theta = compensate_detection(o.dist, o.theta, odo_then, odo_now)
                off = abs(float(np.degrees(wrap_angle(d.theta - theta))))
                if off > self.pan_agree_deg:
                    self.pan_distrust = now
                    self.get_logger().warning(
                        f"pan-tilt and OAK see marker {self.marker_key(d)} {off:.0f} deg apart: the pan-tilt servo is "
                        "not where it was told to be, its frames are ignored", throttle_duration_sec=3.0)
                    return True
        return False

    def _marker_detection_callback(self, msg, topic=None):
        if self.state is None:
            return # odometry not calibrated yet
        if topic == self.aim_camera_topic:   # what the pan-tilt camera sees (lock health)
            now = self.now_seconds()
            for d in msg.detections:   # keyed by the physical spot (both tag families on one box)
                key = self.marker_key(d)
                if key in self.markers:
                    self.aim_seen[tuple(self.markers[key])] = now
                    self.aim_fails.pop(tuple(self.markers[key]), None)

        # unknown markers are discarded; the same physical spot (e.g. both tag
        # families mapped to one post) is used once, so it is not counted twice
        # latency: move every detection from the image's capture time to the present
        motion = None
        t_image = stamp_seconds(msg.header.stamp)
        if t_image > 0 and self.odo_history:
            then = odom_pose_at(self.odo_history, t_image)
            if then is not None:
                motion = (then, self.odo_history[-1][1])

        known = {}
        for d in msg.detections:
            key = self.marker_key(d)
            if (key in self.markers and np.isfinite(d.dist) and np.isfinite(d.theta) and d.dist > 0):
                dist, theta = d.dist, d.theta
                yaw = float(getattr(d, "yaw", float("nan")))   # direction the tag faces (robot frame)
                if motion is not None:
                    dist, theta = compensate_detection(dist, theta, *motion)
                    yaw = float(wrap_angle(yaw - (motion[1][2] - motion[0][2])))   # the robot turned since
                dist, lidar = self._lidar_correct(topic, dist, theta)
                known.setdefault(key, SimpleNamespace(family=d.family, id=d.id, dist=dist, theta=theta, yaw=yaw,
                                                      lidar=lidar, cam=topic))
        detections, spots = [], set()
        for key in sorted(known):
            spot = tuple(self.markers[key])
            if spot not in spots:
                spots.add(spot)
                detections.append(known[key])

        if not detections or self._pan_misplaced(topic, detections):
            return
        self.recent[topic] = (self.now_seconds(), self.odo.copy(), list(detections))
        if self.look is not None:
            self._collect_look(topic, detections)

        # Start-up sweep: only collect; the anchor comes from all sightings at the end of the sweep
        if not self.sweep_done:
            self._collect_sweep(detections)
            return

        # (Re-)anchor by triangulation: before the first fix (pose only in the odom
        # frame), or when the filter has rejected every marker for several frames
        # (it is probably lost, e.g. the robot was picked up / slipped badly).
        if not self.anchored or self.rejects >= self.max_rejects:
            window = self._window_detections(topic, detections)
            fix = self._triangulate(window)
            if fix is not None and self.anchored and all(
                    getattr(d, "cam", topic) == self.aim_camera_topic for d in window):
                turn = abs(float(np.degrees(wrap_angle(fix[2] - self.state[2]))))
                if turn > self.reanchor_max_turn_deg:    # a late servo looks exactly like this; the gyro does not jump
                    self.get_logger().warning(
                        f"re-anchor refused: the pan-tilt alone says the heading is {turn:.0f} deg off "
                        "(late servo?)", throttle_duration_sec=3.0)
                    return
            if fix is not None:
                if self.anchored:
                    self.get_logger().warning(
                        f"EKF rejected markers {self.rejects} frames in a row: re-anchoring by triangulation "
                        f"from {', '.join(self.marker_key(d) for d in window)}.")
                self._anchor(fix)
                for d in window:
                    self.used[tuple(self.markers[self.marker_key(d)])] = (self.now_seconds(), topic, False)
                return
            if not self.anchored:
                return  # one marker cannot fix a pose without a prior

        # EKF update: one range-bearing measurement per marker, any number of markers
        accepted, tried = 0, 0
        now = self.now_seconds()
        if topic == self.aim_camera_topic and now - self.pan_arrived < self.pan_settle_s:
            return        # pan-tilt moving / just arrived: its angle is not certain yet
        for d in detections:
            # frames 30 ms apart repeat the same error: at most one per camera and marker every ekf_period_s
            used_key = (topic, tuple(self.markers[self.marker_key(d)]))
            if now - self.ekf_used.get(used_key, float("-inf")) < self.ekf_period_s:
                continue
            self.ekf_used[used_key] = now
            tried += 1
            sd = self.lidar_sigma_m if d.lidar else distance_sigma(self.distance_sigma_m, d.dist)
            R = np.diag([sd ** 2, self.bearing_sigma_rad ** 2])
            self.state, self.P, d2, ok = ekf_update(
                self.state, self.P, (d.dist, d.theta),
                self.markers[self.marker_key(d)], R, self.gate_chi2)
            if ok:
                accepted += 1
                self.used[tuple(self.markers[self.marker_key(d)])] = (self.now_seconds(), topic, bool(d.lidar))
            else:
                self.get_logger().debug(f"marker {self.marker_key(d)} gated out (d2={d2:.1f})")

        if accepted:
            self.P[[0, 1, 2], [0, 1, 2]] = np.maximum(np.diag(self.P), self.min_var())
            self.last_fix = self.now_seconds()
            self.rejects = 0
        elif tried and (topic != self.aim_camera_topic or self.last_fix is None or self.now_seconds() - self.last_fix > 2.0):
            self.rejects += 1     # (a pan-tilt frame rejected while other frames agree = a late servo, not a lost pose)

    def min_var(self):
        return np.array([self.min_pos_sigma, self.min_pos_sigma, np.deg2rad(self.min_heading_sigma_deg)]) ** 2

    def _window_detections(self, topic, detections):
        """This message's detections plus the other cameras' last ones (at most fix_window_s old),
        moved to the present with the odometry: a fix needs 2 markers, often one per camera."""
        now = self.now_seconds()
        odo_now = self.odo.copy()
        merged, spots = list(detections), {tuple(self.markers[self.marker_key(d)]) for d in detections}
        for other, (t, odo_then, dets) in self.recent.items():
            if other == topic or now - t > self.fix_window_s:
                continue
            for d in dets:
                spot = tuple(self.markers[self.marker_key(d)])
                if spot in spots:
                    continue
                spots.add(spot)
                dist, theta = compensate_detection(d.dist, d.theta, odo_then, odo_now)
                merged.append(SimpleNamespace(family=d.family, id=d.id, dist=dist, theta=theta, cam=other,
                                              lidar=getattr(d, "lidar", False)))
        return merged

    def _triangulate(self, detections):
        """Best triangulated (x, y, heading) over all marker pairs, or None (needs 2+ markers).

        Candidates per pair: the circle intersection and a rigid fit (distance + bearing); with 3+
        markers also the rigid fit of all. The best one is accepted only if every marker agrees
        with it (chi2 <= fix_gate_chi2), so an ill-conditioned pair cannot anchor a wrong pose."""
        best_pose = None
        best_score = float("inf")
        obs = {id(d): (tuple(self.markers[self.marker_key(d)]), (d.dist, d.theta)) for d in detections}

        candidates = []
        for pair in combinations(detections, 2):
            result = self.__triangulation_2p(pair)
            if result is not None:
                candidate = self.__filter_candidates(*result, pair)
                if candidate is not None:
                    candidates.append(candidate)
            candidates.append(rigid_fit([obs[id(d)] for d in pair]))
        if len(detections) >= 3:
            candidates.append(rigid_fit(list(obs.values())))

        for candidate in candidates:
            if candidate is None:
                continue
            score = self._score(candidate, detections)
            if score < best_score:
                best_score = score
                best_pose = candidate

        if best_pose is not None:
            chi2 = fix_chi2(best_pose, list(obs.values()), self.distance_sigma_m, self.bearing_sigma_rad)
            if max(chi2) > self.fix_gate_chi2:
                self.get_logger().info(
                    f"Fix rejected: markers disagree (chi2 {', '.join(f'{c:.0f}' for c in chi2)} > "
                    f"{self.fix_gate_chi2:g}) for pose x={best_pose[0]:.2f}, y={best_pose[1]:.2f}.",
                    throttle_duration_sec=2.0)
                return None
        return best_pose

    def _anchor(self, fix, heading_sigma=None):
        """Initialise the EKF in the field frame from a triangulated pose."""
        self.state = np.array(fix, dtype=float)
        hs = self.init_heading_sigma if heading_sigma is None else heading_sigma
        self.P = np.diag([self.init_pos_sigma ** 2, self.init_pos_sigma ** 2, hs ** 2])
        self.last_fix = self.now_seconds()
        self.rejects = 0
        if not self.anchored:
            self.anchored = True
            self.get_logger().info("Anchored to field frame by first marker fix.")

    def __triangulation_2p(self, detections) -> Optional[Tuple[float, float]]:
        first, second = detections
        p1 = self.markers[self.marker_key(first)]
        p2 = self.markers[self.marker_key(second)]
        tag_dist = np.linalg.norm(p2 - p1)

        d1, d2 = first.dist, second.dist

        # Circles must intersect; a miss within the distance noise is clamped (robot on the
        # marker baseline line) instead of throwing the pair away
        if tag_dist <= 0:
            return None
        miss = max(tag_dist - (d1 + d2), abs(d1 - d2) - tag_dist)
        if miss > 3 * self.distance_sigma_m:
            return None

        x = (d1**2 - d2**2 + tag_dist**2) / (2 * tag_dist)
        y_abs = np.sqrt(max(d1**2 - x**2, 0.0))
        return x, y_abs

    def __filter_candidates(self, x, y_abs, detections) -> Optional[Tuple[float, float, float]]:
        """Select the mirror side, then convert into field coordinates."""
        first, second = detections
        side = np.sin(second.theta - first.theta)

        # collinear bearings are only acceptable when the robot really is on the baseline line
        # (then the mirror side does not matter)
        if abs(side) < self.min_bearing_sin and y_abs > 0.05:
            return None

        y = np.sign(side) * y_abs

        p1 = self.markers[self.marker_key(first)]
        p2 = self.markers[self.marker_key(second)]

        # unit vectors along and perpendicular to the marker baseline
        along = (p2 - p1) / np.linalg.norm(p2 - p1)
        perpendicular = np.array([-along[1], along[0]])
        position = p1 + x * along + y * perpendicular
        field_x, field_y = position

        xmin, xmax, ymin, ymax = FIELD_BOUNDS
        if not (xmin <= field_x <= xmax and ymin <= field_y <= ymax):
            return None

        # heading in pair frame, converted to heading in field frame
        baseline_angle = np.arctan2(along[1], along[0])
        heading = wrap_angle( baseline_angle + np.arctan2(-y, -x) - first.theta )
        return float(field_x), float(field_y), float(heading)

    def _score(self, pose, detections):
        """Compares one candidate against every visible mapped marker"""
        x, y, heading = pose
        score = 0.0

        for detection in detections:
            marker = self.markers[self.marker_key(detection)]
            dx, dy = marker - np.array([x, y])

            predicted_distance = np.hypot(dx, dy)
            predicted_bearing = wrap_angle( np.arctan2(dy, dx) - heading )
            distance_error = ( predicted_distance - detection.dist ) / distance_sigma(self.distance_sigma_m, detection.dist)

            bearing_error = wrap_angle( predicted_bearing - detection.theta ) / self.bearing_sigma_rad
            score += distance_error**2 + bearing_error**2

        return score

    # ---- lidar distance check -------------------------------------------------------------------
    def _scan_callback(self, msg):
        r = np.asarray(msg.ranges, dtype=float)
        r[~np.isfinite(r) | (r < max(msg.range_min, 0.25)) | (r > msg.range_max)] = np.nan   # < 0.25: our own mast
        self.scan = (self.now_seconds(), r, msg.angle_min, msg.angle_increment)

    def _lidar_correct(self, topic, dist, theta):
        """(distance to use, lidar used?) for one detection: the camera distance x the camera's learned
        scale, or the lidar distance when the lidar sees the tag's box in that direction."""
        if (not self.lidar_check or self.scan is None or self.now_seconds() - self.scan[0] > 0.3
                or abs(self.w_gyro) > self.lidar_max_turn):
            return dist * self.cam_scale.get(topic, 1.0), False
        _, ranges, a0, inc = self.scan
        lid = lidar_distance(ranges, a0, inc, dist, theta, self.lidar_x, np.deg2rad(self.lidar_yaw_deg),
                             self.lidar_window_deg)
        still = abs(self.v_odom) <= self.lidar_learn_max_speed and abs(self.w_gyro) <= 0.1
        if (self.lidar_learn and lid is not None and still and lid <= self.lidar_learn_max_dist_m
                and abs(lid - dist) <= self.lidar_agree_frac * lid):
            ratios = self.lidar_ratio.setdefault(topic, deque(maxlen=200))
            ratios.append(lid / dist)
            if len(ratios) >= self.lidar_scale_min_n and len(ratios) % 10 == 0:
                scale = float(np.clip(np.median(ratios), 0.7, 1.4))
                old = self.cam_scale.get(topic, 1.0)
                self.cam_scale[topic] = scale
                if abs(scale - old) > 0.03:
                    self.get_logger().warning(
                        f"Lidar vs camera {topic}: its distances are x{scale:.2f} of the truth "
                        f"(median of {len(ratios)} lidar checks): corrected from now on. "
                        "Far from 1.00: check marker_size_m / camera_info of that camera.")
        scaled = dist * self.cam_scale.get(topic, 1.0)
        if lid is not None and abs(lid - scaled) <= max(0.15, self.lidar_use_frac * scaled):
            return lid, True
        return scaled, False

    def _occluded(self, x, y, heading, now):
        """Marker spots hidden behind something (another rover, a box): the lidar range towards
        them is clearly shorter than their distance. Not worth aiming the pan-tilt at."""
        if not self.lidar_check or self.scan is None or now - self.scan[0] > 0.5:
            return set()
        _, ranges, a0, inc = self.scan
        hidden = set()
        for spot in {tuple(v) for v in self.markers.values()}:
            dx, dy = spot[0] - x, spot[1] - y
            dist = float(np.hypot(dx, dy))
            if dist > 6.0:
                continue
            theta = float(wrap_angle(np.arctan2(dy, dx) - heading))
            lid = lidar_distance(ranges, a0, inc, dist, theta, self.lidar_x, np.deg2rad(self.lidar_yaw_deg),
                                 half_window_deg=3.0, max_spread=0.25)
            if lid is not None and lid < dist - 0.4:
                hidden.add(spot)
        return hidden

    # ---- mode (what the pose is made of) ---------------------------------------------------------
    def _mode(self, now):
        recent = {spot: v for spot, v in self.used.items() if now - v[0] <= 1.0}
        lidar = " + lidar" if any(v[2] for v in recent.values()) else ""
        names = {"/detected_markers_oak": "oak"}
        cams = ", ".join(sorted(f"{names.get(v[1], 'pt')} #{self._spot_id(spot)}" for spot, v in recent.items()))
        if not self.anchored:
            return "NOT_ANCHORED", "odometry only, not tied to the field yet: looking for markers"
        if len(recent) >= 2:
            return "TRIANGULATION", f"{len(recent)} markers ({cams}) + odometry{lidar}"
        if len(recent) == 1:
            return "ONE_MARKER", f"1 marker ({cams}) + odometry{lidar}"
        since = f"{now - self.last_fix:.1f} s" if self.last_fix else "ever"
        return "ODOM_ONLY", f"odometry only, last marker {since} ago"

    def _spot_id(self, spot):
        return next((k.rsplit(":", 1)[1] for k, v in self.markers.items() if tuple(v) == spot), "?")

    def _publish_status(self, now):
        if now - self.status_t < 0.5:
            return
        self.status_t = now
        mode, text = self._mode(now)
        scales = ", ".join(f"{'oak' if 'oak' in t else 'pt'} x{v:.2f}" for t, v in self.cam_scale.items())
        if scales:
            text += f"; camera distance scale (lidar): {scales}"
        self.status_publisher.publish(String(data=f"{mode} {text}"))
        if mode != self.mode_next[0]:
            self.mode_next = (mode, now)
        elif mode != self.mode and now - self.mode_next[1] >= 1.0:
            self.mode = mode
            self.get_logger().info(f"Mode: {mode}: {text}")

    def _sensor_time(self, msg, now):
        """Sensor stamp in s; receive time if the driver leaves it empty."""
        t = stamp_seconds(msg.header.stamp)
        return t if t > 0 else now.nanoseconds * 1e-9

    def _remember_odo(self, t):
        self.odo_history.append((t, self.odo.copy()))
        while self.odo_history and self.odo_history[0][0] < t - self.latency_buffer_s:
            self.odo_history.popleft()

    def _imu_callback(self, msg):
        """Gyro: calibrate the bias while standing still, then integrate the heading."""
        now = self.get_clock().now()
        t = self._sensor_time(msg, now)
        gz = msg.angular_velocity.z
        if self.gyro_last is None or abs(gz - self.gyro_last) > 1e-6:
            self.gyro_change_t = t           # the gyro value moved (a frozen driver repeats one value)
            if self.gyro_frozen and self.gyro_last is not None and abs(gz - self.gyro_last) > 0.05:
                self.gyro_frozen = False
                self.get_logger().warning("IMU gyro alive again: heading from the gyro again.")
        self.gyro_last = gz

        if self.bias is None:
            if self.calib_start is None:
                self.calib_start = now
            self.gyro.append(gz)
            if (now - self.calib_start).nanoseconds * 1e-9 >= self.calib_time:
                bias = sum(self.gyro) / len(self.gyro)
                if len(self.gyro) < 10:
                    # IMU messages missing (Wi-Fi flooded?) or the rover moved: do not start with a broken heading
                    self.get_logger().warning(
                        f"Gyro calibration: only {len(self.gyro)} IMU samples in {self.calib_time:.0f} s "
                        "(check /imu/data_raw rate / Wi-Fi). Calibrating again.")
                    self.gyro, self.calib_start = [], now
                    return
                # NOTE: standing still, this rover's gyro repeats the SAME value (coarse steps): that is
                # normal, not frozen. Frozen = no change while the wheels say we turn (_odom_callback).
                self.bias = bias
                self.state = np.zeros(3)
                self.P = np.diag([self.init_pos_sigma ** 2, self.init_pos_sigma ** 2, self.init_heading_sigma ** 2])
                self.get_logger().info(f"Gyro bias {self.bias:.5f} rad/s, odometry started.")
        elif self.gyro_frozen:
            pass   # rotation from the odometry (_odom_callback); the IMU only keeps the stream 'alive'
        elif self.imu_msg_t is not None and self.state is not None:
            # EKF predict (rotation part); dt from the sensor stamps, not from arrival jitter
            dt = t - self.imu_msg_t
            if 0 < dt < 0.5:
                dtheta = (gz - self.bias) * dt
                self.w_gyro = gz - self.bias
                self.state, self.P = ekf_predict_rotation(
                    self.state, self.P, dtheta, self.gyro_noise_sigma ** 2 * dt)
                self.odo[2] = wrap_angle(self.odo[2] + dtheta)
                self._remember_odo(t)
        self.imu_stamp = now
        self.imu_msg_t = t

    def _odom_callback(self, msg):
        """EKF predict (translation part): wheel speed integrated along the current heading."""
        now = self.get_clock().now()
        t = self._sensor_time(msg, now)
        if self.state is not None and self.odom_msg_t is not None:
            dt = t - self.odom_msg_t
            if 0 < dt < 0.5:
                ds = msg.twist.twist.linear.x * dt
                self.v_odom = msg.twist.twist.linear.x
                w_wheels = msg.twist.twist.angular.z
                if not self.gyro_frozen and self.bias is not None and abs(w_wheels) > 0.4:
                    self.turn_since = t if self.turn_since is None else self.turn_since
                    if (t - self.turn_since > 1.5 and self.gyro_change_t is not None
                            and t - self.gyro_change_t > 1.5):
                        self.gyro_frozen = True
                        self.get_logger().error(
                            f"IMU gyro FROZEN: it repeats {self.gyro_last:+.3f} rad/s while the wheels turn "
                            f"({w_wheels:+.2f} rad/s): heading from the wheel odometry x{self.odom_turn_scale:.2f} "
                            "now (less accurate). Fix: restart the rover bringup.")
                else:
                    self.turn_since = None
                if self.gyro_frozen:
                    # no gyro: wheel turn rate (skid-steer over-reports it: scaled), more process noise
                    w = self.odom_turn_scale * msg.twist.twist.angular.z
                    self.w_gyro = w
                    self.state, self.P = ekf_predict_rotation(
                        self.state, self.P, w * dt, (3 * self.gyro_noise_sigma) ** 2 * dt + (0.3 * w * dt) ** 2)
                    self.odo[2] = wrap_angle(self.odo[2] + w * dt)
                self.state, self.P = ekf_predict_translation(
                    self.state, self.P, ds,
                    (self.odom_noise_frac * ds) ** 2, self.pos_process_sigma ** 2 * dt)
                self.odo[:2] += ds * np.array([np.cos(self.odo[2]), np.sin(self.odo[2])])
                self._remember_odo(t)
        self.odom_stamp = now
        self.odom_msg_t = t

    # ---- start-up camera sweep -------------------------------------------------------------
    def _publish_camera(self, pan):
        command = JointState()
        command.header.stamp = self.get_clock().now().to_msg()
        command.name = ["pt_base_link_to_pt_link1", "pt_link1_to_pt_link2"]
        command.position = [
            float(pan),
            float(np.clip(np.deg2rad(self.camera_tilt_deg), -0.5233333, 1.5707963)),
        ]
        self.camera_publisher.publish(command)
        self.pan_cmd = float(pan)

    def _send_camera(self, pan):
        """Set a new pan target; the camera slews there at pan_rate_deg_s (see _ramp_camera)."""
        now = self.now_seconds()
        self.camera_last_pan = float(pan)
        if self.pan_cmd is None or self.pan_rate_deg_s <= 0:
            first = self.pan_cmd is None
            self._publish_camera(pan)   # first command (position unknown) or ramp disabled
            self.pan_arrived = now + (self.pan_start_wait_s if first else 0.0)
            return
        if abs(pan - self.pan_cmd) > 1e-6:
            self.pan_arrived = float("inf")
            self.pan_ramp_time = now
            self._ramp_camera(now)

    def _ramp_camera(self, now):
        """Move the commanded pan one step towards the target (called every tick, 20 Hz)."""
        if self.pan_cmd is None or self.camera_last_pan is None or self.pan_arrived != float("inf"):
            return
        dt = min(max(now - self.pan_ramp_time, 0.0), 0.1)
        self.pan_ramp_time = now
        error = self.camera_last_pan - self.pan_cmd
        step = np.deg2rad(self.look_rate_deg_s if self.look is not None else self.pan_rate_deg_s) * dt
        if abs(error) <= step:
            self._publish_camera(self.camera_last_pan)
            self.pan_arrived = now
        elif step > 0:
            self._publish_camera(self.pan_cmd + np.sign(error) * step)

    def _collect_sweep(self, detections):
        """Store the sightings of this frame in the odom frame, once the camera has settled."""
        if self.sweep_index is None or self.now_seconds() - self.pan_arrived < self.calib_settle_s:
            return   # still slewing (pan_arrived = inf) or just arrived
        x, y, heading = self.state
        for d in detections:
            key = self.marker_key(d)
            key = self.sweep_spots.setdefault(tuple(self.markers[key]), key)
            angle = heading + d.theta
            self.sweep_samples.setdefault(key, []).append(
                (x + d.dist * np.cos(angle), y + d.dist * np.sin(angle)))
            yaw = getattr(d, "yaw", float("nan"))
            if np.isfinite(yaw):   # direction the tag faces, odom frame
                self.sweep_yaws.setdefault(key, []).append(float(wrap_angle(heading + yaw)))

    def _sweep_step(self, now):
        """Turn the camera through calib_pan_deg, then anchor from everything seen."""
        if self.sweep_done:
            return
        if self.sweep_index is None:
            # nearest-first from where the camera points: no long slew before the first look
            left, at = [float(a) for a in self.calib_pan_deg], np.degrees(self.pan_cmd or 0.0)
            self.sweep_order = []
            while left:
                nxt = min(left, key=lambda a: abs(a - at))
                left.remove(nxt)
                self.sweep_order.append(nxt)
                at = nxt
            self.get_logger().info(
                f"Start-up look: pan {self.sweep_order[0]:+.0f} deg first ({self.calib_dwell_s:.1f} s); "
                f"stops as soon as {self.calib_early_markers} markers or one close marker give a pose, "
                f"else turns on to {self.sweep_order[1:]} deg.")
        elif now < self.pan_arrived + self.calib_dwell_s:
            return   # still slewing, or dwelling at the current angle
        elif (self.calib_early_markers >= 2
                and sum(len(v) >= self.calib_min_frames for v in self.sweep_samples.values())
                >= self.calib_early_markers
                and self._triangulate(sweep_detections(
                    {k: v for k, v in self.sweep_samples.items() if len(v) >= self.calib_min_frames},
                    self.state)) is not None):
            self._finish_sweep()   # enough markers already: no need to look further
            return
        elif self.sweep_index is not None and self.single_anchor and self._single_marker_fix() is not None:
            self._finish_sweep()   # one close marker gives a first pose; the pan-tilt then aims at others
            return
        self.sweep_index = 0 if self.sweep_index is None else self.sweep_index + 1
        if self.sweep_index < len(self.sweep_order):
            self._send_camera(np.clip(np.deg2rad(self.sweep_order[self.sweep_index]), -3.14, 3.14))
            self.sweep_step_start = now
            return
        self._finish_sweep()

    def _finish_sweep(self):
        self.sweep_done = True
        detections = sweep_detections(self.sweep_samples, self.state)
        seen = ", ".join(f"{self.marker_key(d)} ({len(self.sweep_samples[self.marker_key(d)])} frames)"
                         for d in detections) or "none"
        fix = self._triangulate(detections) if len(detections) >= 2 else None
        single = None
        if fix is None and self.single_anchor:
            single = self._single_marker_fix()
            if single is None and self.sweep_index is not None and self.sweep_index >= len(self.sweep_order):
                single = self._single_marker_fix(self.single_far_dist_m)   # whole look done: a farther one
        self.camera_last_update = float("-inf")   # let _aim_camera pick a view right away
        if single is not None:
            fix, key, n, spread = single
            self._anchor(fix, heading_sigma=np.deg2rad(max(self.single_heading_sigma_deg, spread)))
            self.get_logger().info(
                f"Start-up look: no marker pair, start pose from ONE marker {key} "
                f"(distance + bearing + the direction the tag faces, {n} frames, spread {spread:.1f} deg): "
                f"x={fix[0]:.2f}, y={fix[1]:.2f}, heading={np.degrees(fix[2]):.1f} deg.")
        elif fix is not None:
            self._anchor(fix)
            self.get_logger().info(
                f"Start-up look: start pose x={fix[0]:.2f}, y={fix[1]:.2f}, "
                f"heading={np.degrees(fix[2]):.1f} deg from markers {seen}.")
        elif (self.use_start_pose and self.sweep_index is not None
              and self.sweep_index >= len(self.sweep_order)):
            sx, sy, sh = float(self.start_pose[0]), float(self.start_pose[1]), np.deg2rad(float(self.start_pose[2]))
            ox, oy, oh = self.state      # odometry since the start (the robot may have turned)
            fix = (sx + np.cos(sh) * ox - np.sin(sh) * oy, sy + np.sin(sh) * ox + np.cos(sh) * oy,
                   float(wrap_angle(sh + oh)))
            self._anchor(fix, heading_sigma=np.deg2rad(15.0))
            self.P[0, 0] = self.P[1, 1] = 0.30 ** 2
            self.get_logger().warning(
                f"Start-up look: no usable marker anywhere (seen: {seen}): driving on ODOMETRY from the given "
                f"start pose ({sx:+.2f}, {sy:+.2f}, {np.degrees(sh):+.0f} deg) -> now x={fix[0]:.2f}, "
                f"y={fix[1]:.2f}; markers will correct it when they appear.")
        else:
            self._send_camera(0.0)
            why = ""
            if self.single_anchor:
                why = "; single marker: " + (", ".join(
                    f"{k} {len(v)} orientations" for k, v in self.sweep_yaws.items()) or "no orientations")
            self.get_logger().warning(
                f"Start-up look: no usable marker pair (seen: {seen}){why}; "
                "sweeping again.")
        self.sweep_samples.clear()
        self.sweep_spots.clear()
        self.sweep_yaws.clear()

    def _single_marker_fix(self, max_dist=None):
        """(pose, key, frames, spread_deg) from the closest marker with a consistent orientation, or None."""
        max_dist = self.single_max_dist_m if max_dist is None else max_dist
        best = None
        for key, yaws in self.sweep_yaws.items():
            normal = MARKER_NORMALS.get(key.rsplit(":", 1)[-1])
            points = self.sweep_samples.get(key)
            if normal is None or not points or len(yaws) < self.single_min_frames:
                continue
            fix = single_marker_fix(self.markers[key], normal, points, yaws, self.state)
            if fix is None:
                continue
            pose, dist, spread = fix
            if dist > max_dist or spread > self.single_yaw_spread_deg:
                continue
            xmin, xmax, ymin, ymax = FIELD_BOUNDS
            if not (xmin - 0.3 <= pose[0] <= xmax + 0.3 and ymin - 0.3 <= pose[1] <= ymax + 0.3):
                continue
            if best is None or dist < best[0]:
                best = (dist, (pose, key, len(yaws), spread))
        return None if best is None else best[1]

    def _restart_sweep(self):
        self.sweep_done = False
        self.sweep_index = None
        self.sweep_samples.clear()
        self.sweep_spots.clear()
        self.sweep_yaws.clear()

    def _search_step(self, now):
        """Anchored but no accepted marker for a while: step the camera through calib_pan_deg
        (detections keep going to the EKF) until a marker is accepted again."""
        pans = list(self.calib_pan_deg) or [-90.0, 0.0, 90.0]
        if self.search_index is None:
            self.search_index = 0
            self.get_logger().info(
                f"No marker accepted for {self.search_after_s:.1f} s: pan-tilt search {pans} deg.")
        elif now < self.pan_arrived + self.calib_dwell_s or now < self.search_hold_until:
            return
        elif len(pans) > 1:
            # back and forth (0..n-1..0) instead of wrapping: no long slew from one end to the other
            if not 0 <= self.search_index + self.search_dir < len(pans):
                self.search_dir = -self.search_dir
            self.search_index += self.search_dir
        self._send_camera(np.clip(np.deg2rad(pans[self.search_index]), -3.14, 3.14))
        self.search_step_start = now
        self.camera_last_update = now

    def _aim_camera(self, now):
        """Point the pan-tilt camera: start-up look / blind search when lost for long, else the view
        planned from the pose estimate (plan_view)."""
        if self.pose is None or not self.sweep_done:
            return
        # Not anchored after the start-up look (e.g. it failed): look again until a fix.
        if not self.anchored and self.calib_sweep and len(self.calib_pan_deg):
            self._restart_sweep()
            return
        if self.look is not None:
            self._look_step(now)
            return
        if not self.camera_auto or self.agent_done:
            return
        if not self.anchored or self.last_fix is None or now - self.last_fix > self.search_after_s:
            self._search_step(now)   # last resort: the pose may be wrong, look everywhere
            return
        if self.search_index is not None:
            self.search_index = None
            self.camera_last_update = float("-inf")
        if now - self.camera_last_update >= self.aim_period_s:
            self.camera_last_update = now
            self._aim_plan(now)

    def _glimpse_callback(self, msg):
        """The pan-tilt saw a marker while moving (searching or re-aiming) and we have no good marker
        right now: stop the camera on it (the closest one) instead of sweeping past. Only the aim uses
        this; the pose uses the sharp frames once the camera stands still (lidar check + EKF gate)."""
        if self.state is None or not self.camera_auto or not self.sweep_done or not self.anchored:
            return
        if self.agent_done or self.look is not None or self.pan_arrived != float("inf"):
            return   # camera not moving: its normal detections arrive anyway
        now = self.now_seconds()
        searching = self.search_index is not None
        if not searching and self.last_fix is not None and now - self.last_fix < 1.5:
            return   # markers are coming in: let the planned move finish
        best = None
        for d in msg.detections:
            key = self.marker_key(d)
            if key in self.markers and np.isfinite(d.theta) and 0 < d.dist < 6.0:
                if best is None or d.dist < best.dist:
                    best = d
        if best is None:
            return
        limit = np.deg2rad(self.aim_pan_limit_deg)
        pan = float(np.clip(wrap_angle(-best.theta), -limit, limit))   # camera bearing = bearing + pan = 0
        self._send_camera(pan)
        self.glimpse_hold = True
        self.search_hold_until = now + 3.0
        self.view_keys = [self.marker_key(best)]
        self.get_logger().info(f"Pan-tilt: glimpsed {self.marker_key(best)} at {best.dist:.1f} m while moving: "
                               f"stopping on it (pan {np.degrees(pan):+.0f} deg).", throttle_duration_sec=1.0)

    def _aim_plan(self, now):
        """Keep the pan-tilt STILL on a good view; move only when it shows nothing or a clearly
        better view exists (more markers for both cameras together, closer, more central)."""
        if self.pan_arrived == float("inf"):
            return   # still slewing
        held = now - self.pan_arrived
        # markers the current view should show but the pan-tilt does not detect: leave them out a while
        if self.glimpse_hold:
            if held < self.aim_min_hold_s:
                return   # stopped on a glimpsed marker: give it time to deliver sharp detections
            self.glimpse_hold = False
        if held > self.calib_settle_s + self.aim_skip_after_s:
            for key in self.view_keys:
                spot = tuple(self.markers[key])
                if (now - self.aim_seen.get(spot, float("-inf")) > self.aim_skip_after_s
                        and self.aim_skip.get(spot, float("-inf")) <= now):
                    # not detected although in view (too far / oblique for this camera): skip it, longer
                    # each time (4, 8, 16, 32 s) so the camera does not swing back to it every few seconds
                    n = self.aim_fails.get(spot, 0)
                    self.aim_skip[spot] = now + self.aim_skip_s * 2 ** min(n, 3)
                    self.aim_fails[spot] = n + 1
        skip = {spot for spot, until in self.aim_skip.items() if until > now}
        x, y, heading = self.pose
        skip |= self._occluded(x, y, heading, now)
        t = self.aim_lookahead_s
        h_mid = heading + self.w_gyro * t / 2
        future = (x + self.v_odom * t * np.cos(h_mid), y + self.v_odom * t * np.sin(h_mid),
                  heading + self.w_gyro * t)
        current = self.camera_last_pan if self.camera_last_pan is not None else 0.0
        plan = plan_view(future, self.markers, MARKER_NORMALS, current_pan=current, skip=skip,
                         pt_half_fov_deg=self.pt_half_fov_deg, oak_half_fov_deg=self.oak_half_fov_deg,
                         oak_max_dist=self.oak_max_dist_m, max_dist=self.aim_max_dist_m,
                         max_incidence_deg=self.aim_max_incidence_deg, pan_limit_deg=self.aim_pan_limit_deg)
        if plan is None:
            return
        pan, keys, best_v, cur_v, cur_keys = plan
        self.view_keys = cur_keys
        if abs(pan - current) < np.deg2rad(self.aim_min_move_deg):
            return
        # what the pan-tilt REALLY detects now counts more than the prediction: a marker in the image (even
        # one the plan did not expect) is kept; only a clearly better view (2x the gain) replaces it
        seen_now = any(now - t <= self.aim_hold_s for t in self.aim_seen.values())
        gain = self.aim_switch_gain * (2 if seen_now and not cur_keys else 1)
        if not cur_keys and not seen_now and held >= self.aim_hold_s:
            reason = "no marker in the current view"
        elif best_v - cur_v >= gain and held >= self.aim_min_hold_s:
            reason = f"better view ({best_v:.0f} vs {cur_v:.0f})"
        else:
            return
        self.view_keys = keys
        self._send_camera(pan)
        self.get_logger().info(
            f"Pan-tilt -> {np.degrees(pan):+.0f} deg for {', '.join(keys) or 'nothing'} ({reason}; "
            f"held the last view {held:.1f} s).")

    def _tick(self):
        if self.pose is None: return
        self._ramp_camera(self.now_seconds())
        self._sweep_step(self.now_seconds())

        now = self.get_clock().now()
        ages = [(now - t).nanoseconds * 1e-9 for t in (self.odom_stamp, self.imu_stamp) if t is not None]
        if len(ages) < 2 or max(ages) > self.odom_max_age:
            self.get_logger().warning("Odometry/IMU lost, pose not published", throttle_duration_sec=5.0)
            return

        self._aim_camera(self.now_seconds())
        self._publish_status(self.now_seconds())
        x, y, heading = self.pose

        msg = PoseStamped()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = "map" if self.anchored else "odom" # "odom": not yet tied to the field
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.orientation.z = float(np.sin(heading / 2))
        msg.pose.orientation.w = float(np.cos(heading / 2))
        self.pose_publisher.publish(msg)

        # Same pose with the EKF covariance (6x6 row-major: x, y, z, roll, pitch, yaw)
        cov_msg = PoseWithCovarianceStamped()
        cov_msg.header = msg.header
        cov_msg.pose.pose = msg.pose
        cov = np.zeros((6, 6))
        idx = [0, 1, 5]
        cov[np.ix_(idx, idx)] = self.P
        cov_msg.pose.covariance = [float(v) for v in cov.flatten()]
        self.pose_cov_publisher.publish(cov_msg)

        sx, sy, sh = np.sqrt(np.diag(self.P))
        fix_age = f"{self.now_seconds() - self.last_fix:.1f}s ago" if self.last_fix else "never"
        self.get_logger().info(
            f"Field pose: x={x:.2f}, y={y:.2f}, heading={np.degrees(heading):.1f} deg; "
            f"sigma=({sx:.2f} m, {sy:.2f} m, {np.degrees(sh):.1f} deg); "
            f"frame={msg.header.frame_id}; last marker fix {fix_age}",
            throttle_duration_sec=1.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node = Localization()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
