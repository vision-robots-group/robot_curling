import json
import math

import numpy as np

from rclpy.node import Node
from geometry_msgs.msg import Twist
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from .utils import State, wrap, DEFAULTS, TARGETS, plan_path
from .histogram_subscriber import ObjectDetectionSubscriber

class Agent(Node):
    """
    Reads the lidar histogram and ``/field_pose``, publishes ``/cmd_vel``. State machine:
    CRUISE (steer at the goal; inside ``approach_dist`` slow down with the distance and turn on the spot
    if needed; DONE at ``stop_dist``) -> TURN_AWAY -> SIDESTEP -> PASS -> CRUISE.
    CORNER spins in place when both sides are blocked. Before the first marker fix we stand still for up
    to ``wait_anchor_s`` (start-up camera sweep), then drive straight along the start heading.
    """
    def __init__(self, hist_sub: ObjectDetectionSubscriber):
        super().__init__('agent')
        self.hist_sub = hist_sub
        self.origin = None
        self.angle = 0.0
        self.hist = []
        self.pose = None
        self.pose_stamp = None
        self.anchored = False
        self.was_anchored = False
        self.start_heading = None
        self.bearing = 0.0
        self.dist = math.inf
        self.goal = None
        self.heading = 0.0
        self.state = State.CRUISE
        self.sigma = 1
        self.clear_count = 0
        self.s_pass = 0.0
        self.first_pose = None   # time of the first /field_pose (start of the wait for a fix)
        self.now = None
        self.pause_until = None  # final approach: end of the one short stand-still (sharp marker fix)
        self.search_target = None       # no fix yet: heading of the current search step
        self.entry_state, self.entry_xy, self.xy = None, (0.0, 0.0), (0.0, 0.0)   # avoidance progress
        self.still_since = None  # anti-stall (10 s rule)
        self.obs_mem = {}        # lidar points near the target, field frame: grid cell -> (x, y, time)
        self.park = None         # target occupied: the free spot we drive to instead
        self.park_logged = None
        self.park_banned = []    # [(x, y, until)]: parking spots we could not reach (blocked in front)
        self.loc_mode = None     # /localization/status: TRIANGULATION | ONE_MARKER | ODOM_ONLY | NOT_ANCHORED
        self.fix_stop_t = float('-inf')
        self.creep_on = False         # creep mode (last metres to a parking spot) active
        self.creep_path = (float('-inf'), None, None)   # (time, goal, planned path) of the last plan
        self.creep_blocked = None     # creep: blocked since (time)
        self.creep_progress = (0.0, math.inf)   # creep: (time, distance to the spot) of the last real progress
        self.arrive_checks = 0        # stand-still looks at the goal (at most look_max)
        self.look_end = float('-inf') # end of the last stand-still look
        self.look_xy = None           # where the last look at the goal was
        self.last_move = None         # last time a command really moved us (10 s rule)
        self.look_from = None         # start of the current look
        self.look_done = None         # time localization said 'done' (/localization/look)
        self.looked_near = False      # the look on the way (look_dist) is done
        self.scan = None         # latest /scan: (time, robot-frame angles, ranges with nan) for the parking map
        self.search_pause_until = None  # no fix yet: standing still after a search step until then
        self.search_start = None        # no fix yet: start of the current look-around
        self.explore_from = None        # no fix yet: where the current exploration drive started

        self.callback_dict = {
            State.CORNER: self.__corner,
            State.CRUISE: self.__cruise,
            State.TURN_AWAY: self.__turn_away,
            State.SIDESTEP: self.__clear_front,
            State.PASS: self.__drive_by_obstacle,
            State.DONE: self.__done,
        }

        self.__load_config()

        self.create_subscription(PoseStamped, self.pose_topic, self.__pose_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.__scan_callback, qos_profile_sensor_data)
        self.create_subscription(String, '/localization/status',
                                 lambda m: setattr(self, 'loc_mode', m.data.split(' ', 1)[0]), 10)
        self.create_subscription(String, '/localization/look', self.__look_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.map_pub = self.create_publisher(String, '/agent/park_map', 10)   # parking map (Rerun view)
        self.state_pub = self.create_publisher(String, '/agent/state', 10)      # localization stops aiming at DONE
        self.state_pub_t = float('-inf')
        self.map_pub_t = float('-inf')
        self.timer = self.create_timer(1.0 / self.rate, self.step)

    def __load_config(self):
        for k, default in DEFAULTS.items():
            v = self.declare_parameter(k, default).value
            if k.endswith('_deg'): setattr(self, k[:-4], math.radians(v))
            else: setattr(self, k, v)
        if math.isfinite(self.goal_x) and math.isfinite(self.goal_y):
            self.goal = (self.goal_x, self.goal_y)
        else:
            self.goal = TARGETS[self.goal_name]
        self.target = self.goal  # the real target; self.goal = where we drive (a parking spot if occupied)
        self.get_logger().info(f'Goal: {self.goal}, stop {self.stop_dist} m before it')
    def __pose_callback(self, msg):
        q = msg.pose.orientation
        self.pose = (msg.pose.position.x, msg.pose.position.y, 2.0 * math.atan2(q.z, q.w))
        self.anchored = msg.header.frame_id == 'map'
        self.pose_stamp = self.get_clock().now()

    def __scan_callback(self, msg):
        """Raw 360 deg scan (the histogram only covers +-60 deg in 5 deg bins): parking map."""
        r = np.asarray(msg.ranges, dtype=float)
        r[~np.isfinite(r) | (r < max(msg.range_min, 0.05)) | (r > msg.range_max)] = np.nan
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment + self.lidar_yaw
        # ranges seen from the lidar -> seen from the robot centre (lidar lidar_x in front)
        px, py = self.lidar_x + r * np.cos(a), r * np.sin(a)
        # the rover's own body / mast / antennas are in the scan too: drop everything inside the footprint
        # (range 0 = that ray is blocked by ourselves: not an obstacle, but nothing seen behind it either)
        own = (np.abs(px) <= self.robot_half_length + 0.08) & (np.abs(py) <= self.robot_half_width + 0.08)
        ang = np.arctan2(py, px)                     # seen from the robot centre
        ang = np.where(np.isfinite(ang), ang, np.arctan2(np.sin(a), np.cos(a)))
        rng = np.where(own, 0.0, np.hypot(px, py))
        self.scan = (self.get_clock().now().nanoseconds * 1e-9, ang, rng)

    def __scan_fresh(self):
        return self.scan is not None and self.now is not None and self.now - self.scan[0] < 0.3

    def __seen_free(self, pts, x, y, th, margin=0.10):
        """For field points: True where the current scan sees PAST them (a ray in that direction
        is longer than the point's distance + margin): that place is free right now."""
        _, ang, rng = self.scan
        d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        a = np.arctan2(pts[:, 1] - y, pts[:, 0] - x) - th
        a = np.arctan2(np.sin(a), np.cos(a))
        order = np.argsort(ang)
        sa, sr = ang[order], rng[order]
        idx = np.clip(np.searchsorted(sa, a), 0, len(sa) - 1)
        out = np.zeros(len(pts), bool)
        for k in (-2, -1, 0, 1, 2):          # +- a few rays: a gap must be really open
            j = np.clip(idx + k, 0, len(sa) - 1)
            r = sr[j]
            if k == -2:
                out = np.isfinite(r) & (r > d + margin) | ~np.isfinite(r)
            else:
                out &= np.isfinite(r) & (r > d + margin) | ~np.isfinite(r)
        return out

    def publish_cmd(self, v, w):
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        if abs(v) > 0.02 or abs(w) > 0.15:
            self.last_move = self.now
        self.cmd_pub.publish(msg)

    def step(self):
        """Control loop. Execute on each timer tick."""
        hist = self.hist_sub.read()
        now = self.get_clock().now()
        self.now = now.nanoseconds * 1e-9
        fresh = self.pose_stamp is not None and 0 <= (now - self.pose_stamp).nanoseconds / 1e9 <= self.pose_max_age
        blind = hist is None or not any(math.isfinite(d) for d, _ in hist)
        if blind or self.pose is None or not fresh:
            self.publish_cmd(0.0, 0.0)
            return

        if self.now - self.state_pub_t > 0.5:
            self.state_pub_t = self.now
            self.state_pub.publish(String(data='LOOK' if self.look_from is not None else self.state.name))

        x, y, th = self.pose
        if self.first_pose is None:
            self.first_pose = now
            if not self.anchored:
                self.get_logger().info(f'not anchored: waiting up to {self.wait_anchor_s:.0f} s for a marker fix')
        waited = (now - self.first_pose).nanoseconds / 1e9
        if not self.anchored and not self.was_anchored and waited < self.wait_anchor_s:
            self.publish_cmd(0.0, 0.0)   # stand still: sharp images for the start-up camera sweep
            return
        if not self.anchored and not self.was_anchored and self.search_max_s > 0:
            # no fix yet: look around on the spot (stop & turn); nothing after a full turn -> drive
            # explore_m towards the most open direction (avoidance on), then look around again
            if self.explore_from is None:
                if self.search_start is None:
                    self.search_start = self.now
                if self.now - self.search_start < self.search_max_s:
                    self.publish_cmd(*self.__search(th))
                    return
                self.explore_from = (x, y)
                self.start_heading = wrap(th + self.__open_direction(hist))
                self.state, self.origin = State.CRUISE, None
                self.get_logger().info(f'no marker fix after looking around: exploring {self.explore_m:.1f} m '
                                       f'towards {math.degrees(wrap(self.start_heading - th)):+.0f} deg')
            elif math.hypot(x - self.explore_from[0], y - self.explore_from[1]) > self.explore_m:
                self.explore_from = self.search_start = self.search_target = self.search_pause_until = None
                self.publish_cmd(0.0, 0.0)
                return
        if self.start_heading is None:
            self.start_heading = th
        if self.anchored != self.was_anchored:
            self.was_anchored = self.anchored
            if self.state != State.DONE: self.state = State.CRUISE

        if self.anchored:
            self.__remember(hist, x, y, th)
            self.__publish_park_map(x, y, th)
            if self.state != State.DONE:       # parked: keep the spot (no new choices once there)
                self.goal = self.__choose_goal(x, y, th)
            self.dist = math.hypot(self.goal[0] - x, self.goal[1] - y)
            self.bearing = math.atan2(self.goal[1] - y, self.goal[0] - x)
            self.hist = self.__drop_goal(hist, x, y, th)
            if (self.state != State.DONE and self.__arrived(th) and self.look_s > 0 and self.look_from is None
                    and self.arrive_checks < self.look_max and self.now - self.look_end > 1.0
                    and (self.look_xy is None or math.hypot(x - self.look_xy[0], y - self.look_xy[1]) > self.look_again_m)):
                # at the goal: stand still and look before DONE (field 30 Nov: standing still the pose corrected
                # itself by 10-25 cm, after DONE). Off by more than that now: drive the last bit, look again.
                self.arrive_checks += 1
                self.look_xy = (x, y)
                self.__look(f'at the goal (look {self.arrive_checks})')
            elif self.state != State.DONE and self.__arrived(th) and self.look_from is None:
                self.state = State.DONE
                extra = '' if self.park is None else (
                    f' (target occupied: parked {math.hypot(self.goal[0] - self.target[0], self.goal[1] - self.target[1]) * 100:.0f} cm from it)')
                self.get_logger().info(f'-> DONE: target reached, {self.dist * 100:.0f} cm from it by localization{extra}')
        else:
            self.dist, self.bearing, self.hist = math.inf, self.start_heading, hist
        if self.__fix_stop(x, y):
            self.publish_cmd(0.0, 0.0)
            return
        if (self.creep and self.anchored and self.state != State.DONE and self.dist < self.creep_start_m
                and (self.park is not None or self.__crowded(self.goal)) and self.__scan_fresh()):
            # a parking spot, or the target itself with rovers around it. ALWAYS creep there (field 29 Nov:
            # with a line-of-sight condition creep was skipped and the normal final approach, which does
            # not know the other rovers' hidden bodies, drove into two of them)
            self.publish_cmd(*self.__creep(x, y, th))
            return
        self.creep_on = False

        # the corridor test is geometric: use every bin (+-60 deg), not only the +-fov cone, or an
        # obstacle 35-60 deg off the nose but in the robot's path is missed (corner hits)
        front_blocked = any(self.__in_front(d, a) for d, a in self.hist)
        if self.anchored and self.dist < (max(self.approach_dist, 0.9) if self.park is not None else self.approach_dist):
            # final approach: only what is really between us and the spot blocks (a rover parked
            # beside the spot must not start an avoidance manoeuvre)
            reach = min(self.safe_distance, self.dist + self.robot_half_length)
            side = self.robot_half_width + self.brake_margin
            front_blocked = any(math.isfinite(d) and 0 < d * math.cos(a) < reach and abs(d * math.sin(a)) < side
                                for d, a in self.hist)
            facing = abs(wrap(self.bearing - th)) < math.radians(30.0)
            recent_ban = self.park_banned and self.now - (self.park_banned[-1][2] - 20.0) < 3.0
            if front_blocked and self.park is not None and self.state != State.DONE and facing and not recent_ban:
                # a parking spot we cannot reach without an avoidance detour (it sits tight against the
                # rovers): close to it -> stop here; else forget this spot for a while and take the next
                if self.dist <= 0.15:
                    self.state = State.DONE
                    self.get_logger().info(f'-> DONE: parking spot blocked in front, stopping {self.dist * 100:.0f} cm '
                                           f'from it ({math.hypot(x - self.target[0], y - self.target[1]) * 100:.0f} cm '
                                           'from the target)')
                    self.publish_cmd(0.0, 0.0)
                    return
                self.park_banned.append((self.park[0], self.park[1], self.now + 20.0))
                self.get_logger().info(f'parking spot ({self.park[0]:+.2f}, {self.park[1]:+.2f}) not reachable '
                                       '(blocked in front): taking the next one')
                self.park, self.park_logged = None, None
                self.goal = self.__choose_goal(x, y, th)
                self.dist = math.hypot(self.goal[0] - x, self.goal[1] - y)
                self.bearing = math.atan2(self.goal[1] - y, self.goal[0] - x)
                front_blocked = False
        prev = self.state

        if front_blocked and self.state not in (State.CORNER, State.TURN_AWAY, State.DONE):
            if self.state == State.CRUISE:
                self.origin, self.angle = (x, y), self.bearing
                self.sigma = self.__pick_side(0.0)
                self.state = State.TURN_AWAY
            else:
                self.state = State.CORNER

        s, e = self.__errors(x, y) if self.origin is not None else (0.0, 0.0)
        self.xy = (x, y)
        if self.state != self.entry_state:
            self.entry_state, self.entry_xy = self.state, (x, y)
        v, w = self.callback_dict[self.state](th, s, e, front_blocked)
        if self.state != prev:
            self.get_logger().info(f'{prev.name} -> {self.state.name}')
        v = self.__brake(v)
        v, w = self.__unstall(v, w)
        w = max(-self.omega_max, min(self.omega_max, w))
        if self.anchored and self.__scan_fresh():
            v, w = self.__safety_filter(v, w)
        self.publish_cmd(v, w)

    def __safety_filter(self, v, w):
        """EVERY command (any state) is checked against the rover discs (__creep_safe: our 25x23 footprint
        creep_look_s ahead vs one disc per other rover). Field 29 Nov: the avoidance states (CORNER spin,
        SIDESTEP, PASS) only know the lidar points + 12 cm and swung into the hidden bodies of rovers near the
        target. Unsafe -> the same turn only, straight only, a slow reverse, else stop."""
        if abs(v) < 1e-3 and abs(w) < 1e-3:
            return v, w
        for cand in ((v, w), (0.0, w), (v, 0.0), (-0.05, 0.0)):
            if (abs(cand[0]) >= 0.02 or abs(cand[1]) >= 0.15) and self.__creep_safe(*cand, look_s=self.safety_look_s):
                if cand != (v, w):
                    self.get_logger().info(f'safety: ({v:+.2f}, {w:+.2f}) would get too close to a rover -> '
                                           f'({cand[0]:+.2f}, {cand[1]:+.2f})', throttle_duration_sec=2.0)
                return cand
        self.get_logger().info('safety: every move gets too close to a rover: standing still',
                               throttle_duration_sec=2.0)
        return 0.0, 0.0

    def __remember(self, hist, x, y, th):
        """Map of the area around the target (field frame, 3 cm cells, park_memory_s): from the raw
        360 deg scan when available (fine, all around), else from the histogram (+-60 deg).
        Remembered points the current scan sees through (free now: a ghost from pose noise or a
        rover that left) are removed."""
        tx, ty = self.target
        if math.hypot(x - tx, y - ty) > self.park_radius_max + 2.5:
            return
        if self.__scan_fresh():
            _, ang, rng = self.scan
            ok = np.isfinite(rng) & (rng > 0.05) & (rng < 2.5)
            px, py = x + rng[ok] * np.cos(th + ang[ok]), y + rng[ok] * np.sin(th + ang[ok])
            near = np.hypot(px - tx, py - ty) < self.park_radius_max + 0.5
            for qx, qy in zip(px[near], py[near]):
                self.obs_mem[(round(qx / 0.03), round(qy / 0.03))] = (float(qx), float(qy), self.now)
            if self.obs_mem:
                keys = list(self.obs_mem)
                pts = np.array([self.obs_mem[k][:2] for k in keys])
                for k, free in zip(keys, self.__seen_free(pts, x, y, th, margin=0.15)):
                    if free and self.now - self.obs_mem[k][2] > 0.5:
                        del self.obs_mem[k]
        else:
            for d, a in hist:
                if not math.isfinite(d) or d > 2.0:
                    continue
                # the histogram holds the near edge of each inflated disc: remember its centre
                d += self.obstacle_inflation
                px, py = x + d * math.cos(th + a), y + d * math.sin(th + a)
                if math.hypot(px - tx, py - ty) < self.park_radius_max + 0.5:
                    self.obs_mem[(round(px / 0.03), round(py / 0.03))] = (px, py, self.now)
        if len(self.obs_mem) > 50 and int(self.now * 10) % 10 == 0:
            self.obs_mem = {k: v for k, v in self.obs_mem.items() if self.now - v[2] < self.park_memory_s}

    def __static(self, fp):
        """Field-frame points on or beyond the field lines: goal frame and net, barriers, the marker boxes at
        the edge. Not rovers (they never park there): small discs instead of a hidden rover body (Gazebo: the
        goal structure as 'rovers' blocked the empty goal corner)."""
        x0, x1, y0, y1 = self.park_static_box
        return (fp[:, 0] <= x0) | (fp[:, 0] >= x1) | (fp[:, 1] <= y0) | (fp[:, 1] >= y1)

    def __obstacles(self, pts, static=None):
        """Lidar points -> obstacle discs (centres K x 2, radii K).

        Our lidar sees of another rover ONLY its centre parts: its lidar and the pan-tilt servo base (3-7 cm
        from its centre), sometimes an antenna (10-12 cm). Its 25 x 23 cm body is below the scan. So a group of
        points (8 cm links) at most park_rover_max_m long is ONE rover: a disc of park_body_m (0.17 = half
        diagonal, + 1 cm for the centre estimate) around the middle of the group. No extra for long groups: in the
        parking map (20 s, field frame) a rover's 5-10 cm group is smeared to 23-26 cm by localization noise, and
        the former 'half the length beyond 14 cm' made the circles 0.25-0.27 m: the free hole between rovers
        looked closed (field bags 29 Nov, 19:19 and 19:23). Longer groups (barrier, box, two rovers merged): a disc of
        park_point_m around every point. (Field 29 Nov: treating the 19-30 cm rover groups as body surfaces
        with +5/7 cm caused the collisions.)"""
        if static is not None and np.any(static):     # goal / barrier / edge box points: small discs, no grouping
            c1, r1 = self.__obstacles(pts[~static])
            return (np.vstack([c1, pts[static]]),
                    np.concatenate([r1, np.full(int(np.sum(static)), self.park_static_m)]))
        n = len(pts)
        if n == 0:
            return np.zeros((0, 2)), np.zeros(0)
        d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
        adj = d < 0.08
        label = -np.ones(n, int)
        k = 0
        for i in range(n):
            if label[i] >= 0:
                continue
            label[i], stack = k, [i]
            while stack:
                j = stack.pop()
                new = np.flatnonzero(adj[j] & (label < 0))
                label[new] = k
                stack.extend(new.tolist())
            k += 1
        centres, radii = [], []
        for c in range(k):
            idx = np.flatnonzero(label == c)
            ext = float(np.max(d[np.ix_(idx, idx)])) if len(idx) > 1 else 0.0
            if ext <= self.park_rover_max_m:
                q = pts[idx]
                centres.append((q.min(0) + q.max(0)) / 2)
                radii.append(self.park_body_m)   # fixed: no bonus for long groups (see docstring)
            else:
                centres.extend(pts[idx])
                radii.extend([self.park_point_m] * len(idx))
        return np.array(centres, float).reshape(-1, 2), np.array(radii, float)

    def __creep_safe(self, v, w, look_s=None):
        """True if driving (v, w) for creep_look_s brings no obstacle disc (__obstacles: one disc per other
        rover, from the current scan) closer to our footprint than creep_margin. Discs we already are this
        close to (the rover parked beside us) only block if the move gets us closer to them."""
        _, ang, rng = self.scan
        ok = np.isfinite(rng) & (rng > 0.05) & (rng < 1.5)
        if not np.any(ok):
            return True
        hl, hw = self.robot_half_length, self.robot_half_width
        cache = getattr(self, '_obst_cache', None)
        if cache is None or cache[0] != self.scan[0]:      # group the points once per scan
            pts = np.stack([rng[ok] * np.cos(ang[ok]), rng[ok] * np.sin(ang[ok])], 1)
            x, y, th = self.pose                       # robot -> field frame: which points are goal / barrier
            fp = np.stack([x + pts[:, 0] * math.cos(th) - pts[:, 1] * math.sin(th),
                           y + pts[:, 0] * math.sin(th) + pts[:, 1] * math.cos(th)], 1)
            cache = self._obst_cache = (self.scan[0], *self.__obstacles(pts, self.__static(fp)))
        px, py = cache[1][:, 0], cache[1][:, 1]             # disc centres, robot frame
        limit = cache[2] + self.creep_margin                 # disc radius + margin

        def rect_dist(qx, qy):
            dx = np.maximum(np.abs(qx) - hl, 0.0)
            dy = np.maximum(np.abs(qy) - hw, 0.0)
            return np.hypot(dx, dy)
        t = self.creep_look_s if look_s is None else look_s
        dth = w * t
        # pose after the move (robot frame now), arc approximated by the mid-heading chord
        mx, my = v * t * math.cos(dth / 2), v * t * math.sin(dth / 2)
        c, s = math.cos(dth), math.sin(dth)
        qx, qy = px - mx, py - my                  # points seen from the future pose
        fx, fy = c * qx + s * qy, -s * qx + c * qy
        now, after = rect_dist(px, py), rect_dist(fx, fy)
        bad = (after < limit) & (after < now - 1e-3)
        if abs(w) > 1e-3 and abs(v) < 1e-3:        # turning on the spot: the corners sweep the whole arc
            for k in (0.33, 0.66):
                ck, sk = math.cos(dth * k), math.sin(dth * k)
                mid = rect_dist(ck * px + sk * py, -sk * px + ck * py)
                bad |= (mid < limit) & (mid < now - 1e-3)
        return not bool(np.any(bad))

    def __creep_plan(self, x, y):
        """Planned way to the spot past the other rovers: (bearing of a point 15 cm ahead on it, length left),
        or (straight bearing, distance) if there is no plan. Replanned every 0.5 s from the parking map."""
        straight = (self.bearing, self.dist)
        if not self.creep_plan:
            return straight
        if self.now - self.creep_path[0] > 0.5 or self.creep_path[1] != self.goal:
            pts = np.array([(px, py) for px, py, t in self.obs_mem.values() if self.now - t < self.park_memory_s])
            path = None
            if len(pts):
                discs, radii = self.__obstacles(pts, self.__static(pts))
                path = plan_path((x, y), self.goal, discs, radii,
                                 need=self.robot_half_width + self.creep_margin + 0.005, need_goal=self.park_clearance)
            self.creep_path = (self.now, self.goal, path)
        path = self.creep_path[2]
        if not path or len(path) < 3:
            return straight
        p = np.array(path)
        i = int(np.argmin(np.hypot(p[:, 0] - x, p[:, 1] - y)))
        step = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
        left = float(np.sum(step[i:]))
        if left < 0.06:
            return straight
        ahead = np.cumsum(step[i:])
        j = i + 1 + int(np.searchsorted(ahead, 0.15))
        wx, wy = p[min(j, len(p) - 1)] if j < len(p) - 1 else self.goal
        return math.atan2(wy - y, wx - x), max(left, self.dist)

    def __creep(self, x, y, th):
        """Last creep_start_m to a parking spot: no avoidance manoeuvres (their 0.5 m corridor never lets
        the rover into a tight spot), slow, every command checked against the raw scan (__creep_safe)."""
        if self.creep_on and getattr(self, 'creep_spot', None) != self.park:
            self.creep_progress, self.creep_blocked = (self.now, math.inf), None   # a new spot: new progress clock
        self.creep_spot = self.park
        if not self.creep_on:
            self.creep_on, self.creep_blocked = True, None
            self.creep_progress = (self.now, math.inf)
            self.get_logger().info(f'creep: last {self.dist:.2f} m to the parking spot slowly, checked against the raw lidar')
        bearing, left = self.__creep_plan(x, y)
        err = wrap(bearing - th)
        v_want = 0.0 if abs(err) > math.radians(25.0) else max(self.v_min, min(self.creep_v, self.k_approach * self.dist))
        w_want = max(-self.creep_w, min(self.creep_w, self.k_theta * err))
        # progress: less than 3 cm closer to the spot in 3 s counts as blocked too (Gazebo: a tiny heading
        # correction with the forward motion refused kept the rover standing 63 s)
        if left < self.creep_progress[1] - 0.03:
            self.creep_progress = (self.now, left)
        stuck = self.now - self.creep_progress[0] > 3.0
        moving = None
        if not stuck:
            # (no reverse here: it made creep go forward, blocked, back, forward ... 13-18 times in the field, 30 Nov)
            for v, w in ((v_want, w_want), (0.0, w_want), (v_want, 0.0), (0.5 * v_want, w_want)):
                # only commands that really move count (|v| >= 2 cm/s or |w| >= 0.15 rad/s)
                if (abs(v) >= 0.02 or abs(w) >= 0.15) and self.__creep_safe(v, w):
                    moving = (v, w)
                    break
        if moving is not None:
            self.creep_blocked = None
            return moving
        if self.creep_blocked is None:
            self.creep_blocked = self.now
        elif self.now - self.creep_blocked > self.creep_block_s:
            self.creep_progress = (self.now, math.inf)
            self.creep_on, self.creep_blocked = False, None
            if self.dist <= 0.15:
                self.state = State.DONE
                self.get_logger().info(f'-> DONE: creep blocked {self.dist * 100:.0f} cm before the spot: parked '
                                       f'{math.hypot(x - self.target[0], y - self.target[1]) * 100:.0f} cm from the target')
            else:
                gx, gy = self.goal
                self.park_banned.append((gx, gy, self.now + 20.0))   # the target itself too: then it counts as occupied
                what = 'spot' if self.park is not None else 'target'
                self.get_logger().info(f'creep: {what} ({gx:+.2f}, {gy:+.2f}) not reachable without touching: '
                                       + ('taking the next spot' if self.park is not None else 'parking next to it instead'))
                self.park, self.park_logged = None, None
        return 0.0, 0.0

    def __crowded(self, goal, radius=0.6):
        """Remembered lidar points within radius of the goal (rovers around the target)."""
        return any(math.hypot(px - goal[0], py - goal[1]) < radius
                   for px, py, t in self.obs_mem.values() if self.now - t < self.park_memory_s)

    def __still(self):
        """How long we have been standing still (s)."""
        return 0.0 if self.last_move is None or self.now is None else self.now - self.last_move

    def __look_callback(self, msg):
        if msg.data.startswith('done') and self.look_from is not None and self.now is not None \
                and self.now - self.look_from > 1.0:          # (not a late answer to the previous look)
            self.look_done = self.now

    def __look(self, why):
        self.look_from, self.look_done = self.now, None
        self.state_pub.publish(String(data='LOOK'))           # localization turns the pan-tilt to 2+ markers
        self.get_logger().info(f'{why}: standing still up to {self.look_s:.0f} s, looking for 2+ markers')

    def __fix_stop(self, x, y):
        """Stand still for sharp marker fixes: once look_dist before the target, at the goal before DONE
        (see step), and near the target whenever localization has no marker (ODOM_ONLY, at most every
        fix_stop_every_s). A look lasts look_min_s, up to look_s (rule: 10 s); localization ends it ('done')."""
        if not self.anchored or self.state == State.DONE or self.look_s <= 0:
            self.look_from = None
            return False
        if self.look_from is not None:
            waited = self.now - self.look_from
            if (waited < self.look_min_s or (waited < self.look_s and self.look_done is None)) \
                    and self.__still() < self.still_max_s:
                return True
            d = math.hypot(x - self.target[0], y - self.target[1])
            self.get_logger().info(f'look over ({self.loc_mode or "no status"}): {d * 100:.0f} cm from the target')
            self.look_from, self.look_end, self.still_since = None, self.now, None
            self.state_pub.publish(String(data=self.state.name))
            self.fix_stop_t = self.now
            return False
        d = math.hypot(x - self.target[0], y - self.target[1])
        if self.__still() > 2.0:
            return False                 # already standing (creep blocked ...): no look on top of it
        if not self.looked_near and d < self.look_dist and self.state == State.CRUISE:
            self.looked_near = True
            self.__look(f'{d:.1f} m before the target')
            return True
        if (self.loc_mode == 'ODOM_ONLY' and self.now - self.fix_stop_t > self.fix_stop_every_s
                and d < self.fix_stop_dist):
            self.__look('near the target on odometry only')
            return True
        return False

    def __choose_goal(self, x, y, th):
        """The target if the rover fits there, else the free spot closest to it. A spot is free if no
        remembered point is within park_clearance + park_body_m (rovers show only their mast:
        the inflation stands for their body). New spots must also be SEEN free by the current scan
        (not hidden behind a rover). The chosen spot is kept unless it gets blocked or a spot
        park_switch_m closer appears."""
        pts = np.array([(px, py) for px, py, t in self.obs_mem.values() if self.now - t < self.park_memory_s])
        if len(pts) == 0:
            if self.park is not None:
                self.get_logger().info('target free again: driving to it')
            self.park = None
            return self.target
        tx, ty = self.target
        need = self.park_clearance                      # our centre <-> edge of an obstacle disc
        n_pts = len(pts)
        pts, radii = self.__obstacles(pts, self.__static(pts))   # one disc per other rover (see __obstacles)
        clear = lambda c: float(np.min(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - radii))
        if self.park is None and math.hypot(x - tx, y - ty) > self.park_decide_m:
            return self.target   # far away the map is still sparse: decide once close (no hopping)
        target_banned = any(until > self.now and math.hypot(bx - tx, by - ty) < 0.05
                            for bx, by, until in self.park_banned)   # creep could not get onto it
        # hysteresis: once occupied, the target is free again only with 3 cm to spare (field 29 Nov: it
        # flipped occupied <-> free several times a second, each flip a new goal)
        if clear(self.target) >= need + (0.03 if self.park is not None else 0.0) and not target_banned:
            if self.park is not None:
                self.get_logger().info('target free again: driving to it')
            self.park = None
            return self.target
        # the current spot stays while it is (almost) free: no hopping on map noise
        current = self.park if self.park is not None and clear(self.park) >= need - 0.04 else None
        if self.park is not None and current is None:
            self.get_logger().info(f'parking spot ({self.park[0]:+.2f}, {self.park[1]:+.2f}) blocked now: choosing again')
        # Commitment to a side: a spot on the other side of the target (> 90 deg from the current / last
        # spot, seen from the target) costs park_side_m extra. Without it the spot flipped front <-> back
        # of a crowd ~10 times in Gazebo (each flip = a drive around the rovers).
        ref = self.park
        a_ref = None if ref is None else math.atan2(ref[1] - ty, ref[0] - tx)

        def cost(c):
            c = np.atleast_2d(c)
            k = np.hypot(c[:, 0] - tx, c[:, 1] - ty) + 0.05 * np.hypot(c[:, 0] - x, c[:, 1] - y)
            if a_ref is not None:
                a = np.arctan2(c[:, 1] - ty, c[:, 0] - tx) - a_ref
                k = k + self.park_side_m * (np.abs(np.arctan2(np.sin(a), np.cos(a))) > math.pi / 2)
            return k
        best, found, first_r = None, [], None
        for r in np.arange(0.03, self.park_radius_max + 1e-9, 0.03):
            if first_r is not None and r > first_r + self.park_side_m + 0.03:
                break        # farther rings cannot win any more
            n = max(12, int(2 * math.pi * r / 0.03))
            ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
            cand = np.stack([tx + r * np.cos(ang), ty + r * np.sin(ang)], 1)
            dmin = np.min(np.hypot(cand[:, None, 0] - pts[None, :, 0], cand[:, None, 1] - pts[None, :, 1])
                          - radii[None, :], axis=1)
            ok = cand[dmin >= need]
            for bx, by, until in self.park_banned:
                if until > self.now and len(ok):
                    ok = ok[np.hypot(ok[:, 0] - bx, ok[:, 1] - by) > 0.15]
            if len(ok) and self.__scan_fresh():
                ok = ok[self.__seen_free(ok, x, y, th, margin=0.05) | (np.hypot(ok[:, 0] - x, ok[:, 1] - y) < 0.25)]
            if len(ok):
                first_r = r if first_r is None else first_r
                found.append(ok)
        if found:
            ok = np.concatenate(found)
            best = tuple(ok[int(np.argmin(cost(ok)))])
        if best is None:
            return current or self.park or self.target
        if current is None or cost(best)[0] < cost(current)[0] - self.park_switch_m:
            if self.park_logged is None or math.hypot(best[0] - self.park_logged[0], best[1] - self.park_logged[1]) > 0.10:
                self.get_logger().info(f'target occupied: parking at ({best[0]:+.2f}, {best[1]:+.2f}), '
                                       f'{math.hypot(best[0] - tx, best[1] - ty) * 100:.0f} cm from it '
                                       f'(map: {n_pts} lidar points, {len(pts)} obstacles around the target)')
                self.park_logged = best
            self.park = best
        return self.park

    def __publish_park_map(self, x, y, th):
        """2 Hz, JSON on /agent/park_map: what the parking logic knows (tools/live_rerun.py draws it).
        occ = remembered lidar points; free = spots the rover fits (no point within 'need') and the scan
        sees right now; hidden = it would fit, but the scan cannot see it (behind something)."""
        if self.now - self.map_pub_t < 0.5:
            return
        tx, ty = self.target
        if math.hypot(x - tx, y - ty) > self.park_radius_max + 2.5:
            return
        self.map_pub_t = self.now
        need = self.park_clearance
        raw = np.array([(px, py) for px, py, t in self.obs_mem.values() if self.now - t < self.park_memory_s])
        cen, radii = self.__obstacles(raw, self.__static(raw)) if len(raw) else (np.zeros((0, 2)), np.zeros(0))
        free, hidden = [], []
        if len(cen):
            g = np.arange(-self.park_radius_max, self.park_radius_max + 1e-9, 0.06)
            cand = np.array([(tx + a, ty + b) for a in g for b in g if a * a + b * b <= self.park_radius_max ** 2])
            dmin = np.min(np.hypot(cand[:, None, 0] - cen[None, :, 0], cand[:, None, 1] - cen[None, :, 1])
                          - radii[None, :], axis=1)
            ok = cand[dmin >= need]
            if len(ok):
                seen = self.__seen_free(ok, x, y, th, margin=0.05) if self.__scan_fresh() else np.ones(len(ok), bool)
                free, hidden = ok[seen].round(3).tolist(), ok[~seen].round(3).tolist()
        msg = {'t': round(self.now, 2), 'target': [tx, ty], 'need': need, 'radius': self.park_radius_max,
               'obstacles': [[round(float(c[0]), 3), round(float(c[1]), 3), round(float(r), 3)]
                             for c, r in zip(cen, radii) if r > self.park_point_m],
               'decide': self.park_decide_m, 'robot': [round(x, 3), round(y, 3), round(th, 3)],
               'spot': None if self.park is None else [round(self.park[0], 3), round(self.park[1], 3)],
               'banned': [[round(bx, 3), round(by, 3)] for bx, by, until in self.park_banned if until > self.now],
               'occ': raw.round(3).tolist() if len(raw) else [], 'free': free, 'hidden': hidden,
               'state': self.state.name}
        self.map_pub.publish(String(data=json.dumps(msg)))

    def __open_direction(self, hist):
        """Bearing (robot frame) of the farthest lidar reading within +-60 deg (0 if none)."""
        known = [(d, a) for d, a in hist if math.isfinite(d)]
        if not known:
            return 0.0
        d, a = max(known, key=lambda b: (round(b[0], 1), -abs(b[1])))
        return a

    def __search(self, th):
        """No fix yet: turn on the spot by search_turn_deg, stand still search_pause_s, repeat. The camera
        sweep keeps running; the OAK (fixed, long range) looks in a new direction after every step."""
        if self.search_target is None:
            self.get_logger().info(f'still no marker fix: turning on the spot in {math.degrees(self.search_turn):.0f} deg '
                                   f'steps for up to {self.search_max_s:.0f} s')
            self.search_target = wrap(th + self.search_turn)
        if self.search_pause_until is not None:
            if self.now < self.search_pause_until:
                return 0.0, 0.0
            self.search_pause_until = None
            self.search_target = wrap(th + self.search_turn)
        err = wrap(self.search_target - th)
        if abs(err) < self.theta_tol:
            self.search_pause_until = self.now + self.search_pause_s
            return 0.0, 0.0
        return 0.0, math.copysign(self.omega_max, err)

    def __unstall(self, v, w):
        """Competition rule: 10 s without movement is a stop. Standing still this long (not DONE, not a
        planned pause) -> spin on the spot (CORNER) until the front is clear, then re-plan."""
        planned = self.pause_until is not None and self.now < self.pause_until
        # 'still' = not really moving: a braked forward command with a small heading correction
        # (SIDESTEP holding its heading) left the rover standing 45 s in Gazebo before this
        if self.state == State.DONE or planned or abs(v) > 0.01 or abs(w) > 0.15:
            self.still_since = None
            return v, w
        if self.still_since is None:
            self.still_since = self.now
        elif (self.now - self.still_since > self.stall_s and self.park is not None and self.xy is not None
              and math.hypot(self.xy[0] - self.target[0], self.xy[1] - self.target[1]) < self.park_radius_max):
            # parking among rovers: spinning here swings our corners into them -> parked where we are
            self.state, self.still_since = State.DONE, None
            self.get_logger().info(f'-> DONE: parked (stuck {self.stall_s:.0f} s next to the occupied target, '
                                   f'{math.hypot(self.xy[0] - self.target[0], self.xy[1] - self.target[1]) * 100:.0f} cm '
                                   'from it; no spin among the rovers)')
            return 0.0, 0.0
        elif self.now - self.still_since > self.stall_s:
            self.get_logger().info(f'standing still {self.stall_s:.0f} s in {self.state.name}: spinning to re-plan')
            self.state, self.still_since = State.CORNER, None
            return 0.0, self.sigma * self.omega_max
        return v, w

    def __brake(self, v):
        """Last resort: no forward speed if a lidar bin is inside the footprint (+ margin) the rover
        sweeps in the next brake_time s. Turning stays allowed."""
        if v <= 0:
            return v
        reach = self.robot_half_length + self.brake_margin + v * self.brake_time
        side = self.robot_half_width + self.brake_margin
        for d, a in self.hist:
            if math.isfinite(d) and 0 < d * math.cos(a) < reach and abs(d * math.sin(a)) < side:
                return 0.0
        return v

    def __arrived(self, th):
        """On the target: within stop_dist, or within pass_radius with the target behind us (we would
        only drive away from it again)."""
        if self.dist <= (self.park_stop_dist if self.park is not None else self.stop_dist):
            return True
        # (parking: at most 4 cm, else it stopped 10 cm short of its spot: field 29 Nov goal corner)
        radius = min(self.pass_radius, 0.04) if self.park is not None else self.pass_radius
        return self.dist <= radius and abs(wrap(self.bearing - th)) > math.pi / 2

    def __drop_goal(self, hist, x, y, th):
        keep = []
        for d, a in hist:
            if math.isfinite(d):
                px, py = x + d * math.cos(th + a), y + d * math.sin(th + a)
                if math.hypot(px - self.target[0], py - self.target[1]) < self.goal_ignore_radius: continue
            keep.append((d, a))
        return keep

    def __errors(self, x, y):
        dx, dy = x - self.origin[0], y - self.origin[1]
        s = dx * math.cos(self.angle) + dy * math.sin(self.angle)
        e = -dx * math.sin(self.angle) + dy * math.cos(self.angle)
        return s, e

    def __hold(self, th, target):
        w = self.k_theta * wrap(target - th)
        return max(-self.omega_max, min(self.omega_max, w))

    def __sector(self, side):
        return [(d, a) for d, a in self.hist if self.side_start <= side * a <= self.side_limit]

    def __side_clear(self, side):
        return all(not d < self.safe_distance for d, _ in self.__sector(side))

    def __in_front(self, d, a):
        return d * math.cos(a) < self.safe_distance and abs(d * math.sin(a)) < self.half_width

    def __pick_side(self, e):
        bins = sorted(self.hist, key=lambda b: b[1])
        blocked = [not math.isfinite(d) or d < self.near_dist for d, _ in bins]
        seeds = [k for k, (d, a) in enumerate(bins) if abs(a) <= self.fov and self.__in_front(d, a)]
        towards_line = -1 if e > 0 else 1
        if not seeds: return towards_line
        i = j = min(seeds, key=lambda k: abs(bins[k][1]))
        while i > 0 and blocked[i - 1]: i -= 1
        while j < len(bins) - 1 and blocked[j + 1]: j += 1
        left = math.pi if j == len(bins) - 1 else bins[j][1]
        right = math.pi if i == 0 else -bins[i][1]
        if abs(left - right) < 1e-6: return towards_line
        return 1 if left < right else -1

    def __speed(self, v_min):
        front = [d * math.cos(a) if abs(d * math.sin(a)) < self.half_width else math.inf
                 for d, a in self.hist if math.isfinite(d) and abs(a) < math.pi / 2]
        if not front: return v_min
        k = max(0.0, min(1.0, (min(front) - self.safe_distance) / self.ramp))
        return v_min + k * (self.v_max - v_min)

    def __cruise(self, th, s, e, front_blocked):
        v = self.__speed(self.v_slow)
        err = wrap(self.bearing - th)
        if self.dist < self.goal_slow_dist: v = min(v, self.v_slow)
        if self.dist < self.approach_dist:
            # final approach: slow down with the distance (no overshoot), turn on the spot when the
            # target is far off the nose (no circling around it)
            if self.approach_pause_s > 0 and self.pause_until is None:
                self.pause_until = self.now + self.approach_pause_s
                self.get_logger().info(f'final approach: {self.dist:.2f} m to go, standing still '
                                       f'{self.approach_pause_s:.1f} s for a sharp marker fix')
            if self.pause_until is not None and self.now < self.pause_until:
                return 0.0, 0.0
            v = min(v, max(self.v_min, self.k_approach * self.dist))
            if abs(err) > self.turn_in_place: v = 0.0
        return v, self.k_theta * err

    def __turn_away(self, th, s, e, front_blocked):
        if not self.__side_clear(1) and not self.__side_clear(-1):
            self.state = State.CORNER
            return 0.0, 0.0
        target = self.angle + self.sigma * self.theta_avoid
        if abs(wrap(target - th)) < self.theta_tol:
            self.state = State.CORNER if front_blocked else State.SIDESTEP
            self.clear_count, self.heading = 0, target
        return self.v_turn, self.__hold(th, target)

    def __travelled(self):
        return math.hypot(self.xy[0] - self.entry_xy[0], self.xy[1] - self.entry_xy[1])

    def __clear_front(self, th, s, e, front_blocked):
        if self.__travelled() > self.avoid_max_m:
            self.state = State.CRUISE   # side-stepped far enough (or parallel to the line): re-plan
            return 0.0, 0.0
        self.clear_count = 0 if front_blocked else self.clear_count + 1
        if self.clear_count >= self.clear_ticks and abs(e) >= self.e_min:
            self.state, self.s_pass = State.PASS, s
        return self.v_slow, self.__hold(th, self.heading)

    def __drive_by_obstacle(self, th, s, e, front_blocked):
        if self.__travelled() > self.avoid_max_m + self.pass_min:
            self.state = State.CRUISE
            return 0.0, 0.0
        if not self.__side_clear(-self.sigma): self.s_pass = s
        elif s - self.s_pass >= self.pass_min: self.state = State.CRUISE
        return self.__speed(self.v_slow), self.__hold(th, self.angle)

    def __corner(self, th, s, e, front_blocked):
        if not front_blocked: self.state, self.clear_count, self.heading = State.SIDESTEP, 0, th
        return 0.0, self.sigma * self.omega_max

    def __done(self, th, s, e, front_blocked):
        return 0.0, 0.0
