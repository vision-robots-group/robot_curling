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
from sensor_msgs.msg import Imu


DEFAULTS = {

    # Tag positions (front face of each box). Measured at the box centres, then moved 0.15 m
    # (half the 0.30 m box) towards the field.

    "marker_map": json.dumps({
      "tag36h11:0": [-0.751,  0.000],
      "tag36h11:1": [-1.529, -2.912],
      "tag36h11:2": [-1.514,  3.019],
      "tag36h11:3": [ 1.528, -2.912],
      "tag36h11:4": [ 1.514,  3.019],
      "tag36h11:5": [ 4.512,  0.000],

      "tagStandard41h12:0": [-0.751,  0.000],
      "tagStandard41h12:1": [-1.529, -2.912],
      "tagStandard41h12:2": [-1.514,  3.019],
      "tagStandard41h12:3": [ 1.528, -2.912],
      "tagStandard41h12:4": [ 1.514,  3.019],
      "tagStandard41h12:5": [ 4.512,  0.000]
    }),
    # One topic per camera (NOT the fused /detected_markers: marker_fusion re-publishes a camera's
    # last list each time the other camera sends one, so the EKF would use one measurement 2-3x)
    "detection_topics": ["/detected_markers_pt", "/detected_markers_oak"],
    "latency_buffer_s": 1.0,      # s; odometry history used to move a detection to the present
    "search_after_s": 2.0,        # s; no accepted marker for this long -> pan-tilt search pattern
    "min_bearing_sin": 0.05,
    "distance_sigma_m": 0.15,
    "bearing_sigma_rad": 0.10,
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
    # Pan-tilt aiming while anchored. "lock": aim at the best (closest, most frontal) marker(s) and
    # keep the camera still while they stay near the image centre; move only when they leave the
    # centre region (or are lost) for aim_hold_s. "best_view": optimal_pan_camera (re-aims 2x/s).
    "aim_mode": "lock",
    "aim_camera_topic": "/detected_markers_pt",  # detections of the pan-tilt camera (lock health)
    "aim_max_dist_m": 2.65,       # m; markers up to here are preferred (measured: reliable at 45 deg)
    "aim_max_incidence_deg": 45.0,  # deg; angle between the tag's normal and the line to the robot
    "aim_sweet_deg": 20.0,        # deg; half-width of the image centre region the locked markers must stay in
    "aim_hold_s": 0.8,            # s; a locked marker may be out of the centre / not detected this long
    "aim_lookahead_s": 1.0,       # s; aim where the robot will be (driving), so the lock lasts longer
    "aim_pan_limit_deg": 150.0,   # deg; |pan| limit of the aim commands
    "odom_topic": "/odom",
    "imu_topic": "/imu/data_raw",
    "calib_time": 3.0,        # s; gyroscope bias estimation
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
    "max_rejects": 5,             # consecutive frames with every marker gated out -> re-anchor by triangulation
}


# Outer edges of the field lines, in meters; (0,0) is field center. The side boxes (ids 1-4) and
# the goal box (id 5) stand just outside the field: their tag face touches the outer edge of the line.
# No box on the -x end: mirrored from +x.
FIELD_BOUNDS = (-4.512, 4.512, -2.912, 3.019)

TARGETS = {
    "penalty_mark": (3.168, 0.000),
    "goal_corner_right": (3.880, 1.100),
    "goal_corner_left": (3.880, -1.080),
    "penalty_corner_right": (2.838, 1.980),
    "penalty_corner_left": (2.858, -1.963),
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


def optimal_pan_camera(pose, markers, current_pan=0.0, max_distance=4.0, fov_deg=120.0, marker_normals=None, min_bearing_sin=0.05):
    """Return a pan command in radians; None means hold the current view.    """
    if pose is None:
        return None

    x, y, heading = pose
    observations = []
    seen = set()
    
    for key, point in markers.items():
        point = np.asarray(point, dtype=float)
        identity = tuple(point)
        if identity in seen:
            continue
        seen.add(identity)

        delta = point - np.array([x, y])
        distance = float(np.linalg.norm(delta))
        if not 0.25 <= distance <= max_distance:
            continue
        normal = (marker_normals or {}).get(key.rsplit(":", 1)[-1])
        if normal is not None and np.dot(-delta, normal) <= 0:
            continue

        bearing = float(wrap_angle(np.arctan2(delta[1], delta[0]) - heading))
        observations.append((bearing, distance))

    if not observations:
        return None

    angles = np.array([item[0] for item in observations])
    distances = np.array([item[1] for item in observations])
    half_fov = np.deg2rad(fov_deg) / 2

    def evaluate(pan):
        inside = np.flatnonzero(np.abs(wrap_angle(angles + pan)) <= half_fov)
        usable = any(
            abs(np.sin(angles[j] - angles[i])) >= min_bearing_sin
            for i, j in combinations(inside, 2)
        )
        if not usable:
            return None
        return ( -len(inside), float(np.max(distances[inside])), abs(pan - current_pan))

    candidates = [current_pan]
    
    for i, j in combinations(range(len(angles)), 2):
        separation = float(wrap_angle(angles[j] - angles[i]))
        if abs(separation) > 2 * half_fov:
            continue
        centre = float(wrap_angle(angles[i] + separation / 2))
        candidates.append(float(np.clip(-centre, -3.14, 3.14)))

    choices = []
    for pan in candidates:
        score = evaluate(pan)
        if score is not None:
            choices.append((score, pan))

    if choices:
        best_score, best_pan = min(choices, key=lambda item: item[0])
        current_score = evaluate(current_pan)
        # keeps a view unless proximity improves by more than 15%
        if (current_score is not None and current_score[0] == best_score[0]
                and current_score[1] <= 1.15 * best_score[1]):
            return current_pan
        return best_pan

    # if no usable pair fits: we aim at the nearest single marker
    return float(np.clip(-angles[np.argmin(distances)], -3.14, 3.14))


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


def fix_chi2(pose, observations, distance_sigma, bearing_sigma):
    """Per marker chi2 of a pose against (map point, (dist, theta)) observations."""
    x, y, heading = pose
    out = []
    for (mx, my), (dist, theta) in observations:
        dx, dy = mx - x, my - y
        e_d = (np.hypot(dx, dy) - dist) / distance_sigma
        e_b = wrap_angle(np.arctan2(dy, dx) - heading - theta) / bearing_sigma
        out.append(float(e_d ** 2 + e_b ** 2))
    return out


def lock_target(pose, markers, marker_normals, current_pan=0.0, max_dist=2.65, max_incidence_deg=45.0,
                fallback_dist=4.0, fallback_incidence_deg=60.0, sweet_deg=20.0, pan_limit_deg=150.0,
                oak_half_fov_deg=35.0):
    """Pan (rad) that puts the best marker(s) in the image centre, and their keys; None if none.

    A marker is a candidate when it is facing the robot: tier 1 = within max_dist and
    max_incidence_deg (reliable for the pan-tilt), tier 2 = within the fallback limits.
    Options: one marker in the centre, or two markers close enough in bearing to both fit in the
    centre region (2 x sweet_deg). Best = lowest tier, then more markers, then closest (largest
    distance of the option; markers the fixed OAK already sees count 0.3 m further), then the
    smallest camera move. Pan convention as optimal_pan_camera: camera bearing = bearing + pan.
    """
    if pose is None:
        return None
    x, y, heading = pose
    obs, spots = [], set()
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
            if cos_inc <= 0:
                continue   # the tag faces away from the robot
            incidence = float(np.degrees(np.arccos(min(1.0, cos_inc))))
        if dist <= max_dist and incidence <= max_incidence_deg:
            tier = 1
        elif dist <= fallback_dist and incidence <= fallback_incidence_deg:
            tier = 2
        else:
            continue
        bearing = float(wrap_angle(np.arctan2(delta[1], delta[0]) - heading))
        in_oak = abs(bearing) <= np.deg2rad(oak_half_fov_deg)
        obs.append((key, bearing, dist, tier, in_oak))
    if not obs:
        return None

    limit = np.deg2rad(pan_limit_deg)
    sweet = np.deg2rad(sweet_deg)
    options = [(o,) for o in obs]
    options += [(a, b) for a, b in combinations(obs, 2)
                if abs(wrap_angle(a[1] - b[1])) <= 2 * sweet * 0.9]
    best = None
    for option in options:
        if len(option) == 1:
            centre = option[0][1]
        else:
            centre = float(wrap_angle(option[0][1] + wrap_angle(option[1][1] - option[0][1]) / 2))
        pan = float(wrap_angle(-centre))
        if abs(pan) > limit:
            continue
        reach = max(o[2] for o in option) + (0.3 if all(o[4] for o in option) else 0.0)
        cost = (max(o[3] for o in option), -len(option), reach, abs(pan - current_pan))
        if best is None or cost < best[0]:
            best = (cost, pan, [o[0] for o in option])
    if best is None:
        return None
    return best[1], best[2]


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
        self.pan_cmd = 0.0                # pan actually commanded now (ramps towards the target);
                                          # the servo starts at 0 (joint_state_publisher default)
        self.pan_arrived = float("-inf")  # time the ramp reached the target; inf while moving
        self.pan_ramp_time = None
        self.search_dir = 1
        # start-up sweep state
        self.sweep_done = not self.calib_sweep or len(self.calib_pan_deg) == 0
        self.sweep_index = None       # index into calib_pan_deg; None = not started
        self.sweep_step_start = None
        self.sweep_samples = {}       # marker key -> [(x, y) in the odom frame]
        self.sweep_spots = {}         # physical spot -> marker key (both tag families on one box count once)
        self.sweep_order = []         # pan angles (deg) of the current sweep, nearest-first
        self.recent = {}              # topic -> (receive time, odo pose then, [detections]) for re-anchoring
        # pan-tilt lock (aim_mode "lock")
        self.lock_keys = None         # marker keys the camera is aimed at
        self.lock_bad_since = None    # first time the lock looked bad (out of the centre / not seen)
        self.aim_seen = {}            # marker spot (x, y) -> last time the pan-tilt camera detected it
        self.v_odom = 0.0             # m/s, last wheel speed (lookahead)
        self.w_gyro = 0.0             # rad/s, last bias-corrected yaw rate (lookahead)
        for topic in self.detection_topics:
            self.create_subscription(DetectionArray, topic,
                                     lambda msg, t=topic: self._marker_detection_callback(msg, t), 10)
        self.create_subscription(Odometry, self.odom_topic, self._odom_callback, 10)
        self.create_subscription(Imu, self.imu_topic, self._imu_callback, 50)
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

    def _marker_detection_callback(self, msg, topic=None):
        if self.state is None:
            return # odometry not calibrated yet
        if topic == self.aim_camera_topic:   # what the pan-tilt camera sees (lock health)
            now = self.now_seconds()
            for d in msg.detections:   # keyed by the physical spot (both tag families on one box)
                key = self.marker_key(d)
                if key in self.markers:
                    self.aim_seen[tuple(self.markers[key])] = now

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
                if motion is not None:
                    dist, theta = compensate_detection(dist, theta, *motion)
                known.setdefault(key, SimpleNamespace(family=d.family, id=d.id, dist=dist, theta=theta))
        detections, spots = [], set()
        for key in sorted(known):
            spot = tuple(self.markers[key])
            if spot not in spots:
                spots.add(spot)
                detections.append(known[key])

        if not detections:
            return
        self.recent[topic] = (self.now_seconds(), self.odo.copy(), list(detections))

        # Start-up sweep: only collect; the anchor comes from all sightings at the end of the sweep
        if not self.sweep_done:
            self._collect_sweep(detections)
            return

        # (Re-)anchor by triangulation: before the first fix (pose only in the odom
        # frame), or when the filter has rejected every marker for several frames
        # (it is probably lost, e.g. the robot was picked up / slipped badly).
        if not self.anchored or self.rejects >= self.max_rejects:
            fix = self._triangulate(self._window_detections(topic, detections))
            if fix is not None:
                if self.anchored:
                    self.get_logger().warning(
                        f"EKF rejected markers {self.rejects} frames in a row: re-anchoring by triangulation.")
                self._anchor(fix)
                return
            if not self.anchored:
                return  # one marker cannot fix a pose without a prior

        # EKF update: one range-bearing measurement per marker, any number of markers
        R = np.diag([self.distance_sigma_m ** 2, self.bearing_sigma_rad ** 2])
        accepted = 0
        for d in detections:
            self.state, self.P, d2, ok = ekf_update(
                self.state, self.P, (d.dist, d.theta),
                self.markers[self.marker_key(d)], R, self.gate_chi2)
            if ok:
                accepted += 1
            else:
                self.get_logger().debug(f"marker {self.marker_key(d)} gated out (d2={d2:.1f})")

        if accepted:
            self.last_fix = self.now_seconds()
            self.rejects = 0
        else:
            self.rejects += 1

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
                merged.append(SimpleNamespace(family=d.family, id=d.id, dist=dist, theta=theta))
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

    def _anchor(self, fix):
        """Initialise the EKF in the field frame from a triangulated pose."""
        self.state = np.array(fix, dtype=float)
        self.P = np.diag([self.init_pos_sigma ** 2, self.init_pos_sigma ** 2, self.init_heading_sigma ** 2])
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
            distance_error = ( predicted_distance - detection.dist ) / self.distance_sigma_m

            bearing_error = wrap_angle( predicted_bearing - detection.theta ) / self.bearing_sigma_rad
            score += distance_error**2 + bearing_error**2

        return score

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

        if self.bias is None:
            if self.calib_start is None:
                self.calib_start = now
            self.gyro.append(gz)
            if (now - self.calib_start).nanoseconds * 1e-9 >= self.calib_time:
                self.bias = sum(self.gyro) / len(self.gyro)
                self.state = np.zeros(3)
                self.P = np.diag([self.init_pos_sigma ** 2, self.init_pos_sigma ** 2, self.init_heading_sigma ** 2])
                self.get_logger().info(f"Gyro bias {self.bias:.5f} rad/s, odometry started.")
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
            self._publish_camera(pan)   # first command (position unknown) or ramp disabled
            self.pan_arrived = now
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
        step = np.deg2rad(self.pan_rate_deg_s) * dt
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
                f"Camera calibration sweep: pan {self.sweep_order} deg, "
                f"{self.calib_dwell_s:.1f} s each, slewing at {self.pan_rate_deg_s:.0f} deg/s; "
                f"ends early with {self.calib_early_markers} markers.")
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
        self.camera_last_update = float("-inf")   # let _aim_camera pick a view right away
        if fix is not None:
            self._anchor(fix)
            self.get_logger().info(
                f"Camera calibration sweep: start pose x={fix[0]:.2f}, y={fix[1]:.2f}, "
                f"heading={np.degrees(fix[2]):.1f} deg from markers {seen}.")
        else:
            self._send_camera(0.0)
            self.get_logger().warning(
                f"Camera calibration sweep: no usable marker pair (seen: {seen}); "
                "sweeping again.")
        self.sweep_samples.clear()
        self.sweep_spots.clear()

    def _restart_sweep(self):
        self.sweep_done = False
        self.sweep_index = None
        self.sweep_samples.clear()
        self.sweep_spots.clear()

    def _search_step(self, now):
        """Anchored but no accepted marker for a while: step the camera through calib_pan_deg
        (detections keep going to the EKF) until a marker is accepted again."""
        pans = list(self.calib_pan_deg) or [-90.0, 0.0, 90.0]
        if self.search_index is None:
            self.search_index = 0
            self.get_logger().info(
                f"No marker accepted for {self.search_after_s:.1f} s: pan-tilt search {pans} deg.")
        elif now < self.pan_arrived + self.calib_dwell_s:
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
        """Point the pan-tilt camera: start-up sweep / search when lost, else the best view
        (at most twice per second)."""
        if self.pose is None or not self.sweep_done:
            return
        # Not anchored after the start-up sweep (e.g. it failed): sweep again until a fix.
        # Before, the camera stayed at pan 0 forever and the robot could never anchor.
        if not self.anchored and self.calib_sweep and len(self.calib_pan_deg):
            self._restart_sweep()
            return
        if not self.camera_auto:
            return
        if not self.anchored or self.last_fix is None or now - self.last_fix > self.search_after_s:
            self._search_step(now)   # before: the camera froze exactly when it had to look around
            return
        if self.search_index is not None:
            self.search_index = None
            self.camera_last_update = float("-inf")
        if self.aim_mode == "lock":
            if now - self.camera_last_update >= 0.2:
                self.camera_last_update = now
                self._aim_lock(now)
            return
        if now - self.camera_last_update < 0.5:
            return
        self.camera_last_update = now
        current_pan = self.camera_last_pan if self.camera_last_pan is not None else 0.0
        
        pan = optimal_pan_camera(
            self.pose, self.markers, current_pan=current_pan,
            max_distance=self.camera_max_distance_m,
            fov_deg=self.camera_fov_deg, marker_normals=MARKER_NORMALS,
            min_bearing_sin=self.min_bearing_sin,
        )
        
        if pan is None:
            return
        if (self.camera_last_pan is not None and abs(pan - self.camera_last_pan) < np.deg2rad(5.0)):
            return
        self._send_camera(pan)

    def _lock_health(self, now):
        """None if the current lock is fine, else the reason it is not."""
        if not self.lock_keys:
            return "no lock"
        pan = self.camera_last_pan if self.camera_last_pan is not None else 0.0
        x, y, heading = self.pose
        sweet = np.deg2rad(self.aim_sweet_deg)
        grace = now - self.pan_arrived < self.calib_settle_s + self.aim_hold_s   # just arrived
        seen = False
        for key in self.lock_keys:
            dx, dy = self.markers[key] - np.array([x, y])
            if abs(wrap_angle(np.arctan2(dy, dx) - heading + pan)) > sweet:
                return f"{key} left the image centre"
            if np.hypot(dx, dy) > self.camera_max_distance_m:
                return f"{key} too far"
            seen = seen or now - self.aim_seen.get(tuple(self.markers[key]), float("-inf")) <= self.aim_hold_s
        if not (seen or grace):
            return "locked markers not detected"
        return None

    def _aim_lock(self, now):
        """Sweet-spot lock: keep the camera still while the locked markers stay near the image
        centre and are detected; re-aim only after they were out / lost for aim_hold_s."""
        if self.pan_arrived == float("inf"):
            return   # still slewing
        reason = self._lock_health(now)
        if reason is None:
            self.lock_bad_since = None
        else:
            if self.lock_keys and reason != "no lock":
                if self.lock_bad_since is None:
                    self.lock_bad_since = now
                if now - self.lock_bad_since < self.aim_hold_s:
                    return   # wait: detections often come back within a few frames
        x, y, heading = self.pose
        t = self.aim_lookahead_s
        h_mid = heading + self.w_gyro * t / 2
        future = (x + self.v_odom * t * np.cos(h_mid), y + self.v_odom * t * np.sin(h_mid),
                  heading + self.w_gyro * t)
        current = self.camera_last_pan if self.camera_last_pan is not None else 0.0
        target = lock_target(
            future, self.markers, MARKER_NORMALS, current_pan=current,
            max_dist=self.aim_max_dist_m, max_incidence_deg=self.aim_max_incidence_deg,
            fallback_dist=self.camera_max_distance_m, sweet_deg=self.aim_sweet_deg,
            pan_limit_deg=self.aim_pan_limit_deg)
        if target is None:
            return
        pan, keys = target
        if reason is None:
            # the lock is fine: only switch to a clearly better (reliable, closer) target
            if set(keys) == set(self.lock_keys):
                return
            def worst(ks):
                return max(float(np.hypot(*(self.markers[k] - np.array(future[:2])))) for k in ks)
            if worst(keys) > 0.75 * worst(self.lock_keys) or worst(keys) > self.aim_max_dist_m:
                return
            reason = "closer markers"
        self.lock_keys, self.lock_bad_since = keys, None
        if abs(pan - current) > np.deg2rad(5.0):
            self._send_camera(pan)
            self.get_logger().info(
                f"Pan-tilt lock on {', '.join(keys)} at pan {np.degrees(pan):+.0f} deg ({reason}).")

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
