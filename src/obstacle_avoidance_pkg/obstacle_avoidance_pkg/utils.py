from enum import Enum, auto
import heapq
import math

import numpy as np

class State(Enum):
    CRUISE = auto()
    TURN_AWAY = auto()
    SIDESTEP = auto()
    PASS = auto()
    CORNER = auto()
    DONE = auto()

def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))

# Duck positions on the field (x, y) in meters, (0,0) = center. Same values as localization.py.
TARGETS = {
    'penalty_mark': (3.180, 0.000),
    'goal_corner_right': (3.880, 1.090),
    'goal_corner_left': (3.880, -1.110),
    'penalty_corner_right': (2.840, 2.015),
    'penalty_corner_left': (2.840, -1.985),
}

DEFAULTS = {
    'pose_topic': '/field_pose',
    'goal_name': 'penalty_mark',   # key of TARGETS; ignored if goal_x and goal_y are set
    'goal_x': float('nan'),
    'goal_y': float('nan'),
    'stop_dist': 0.15,             # m; stop this far from the duck
    'approach_dist': 0.6,          # m; final approach: speed ~ distance, turn on the spot if needed
    'k_approach': 0.6,             # 1/s; final approach speed = k_approach * distance ...
    'v_min': 0.05,                 # m/s; ... but at least this
    'turn_in_place_deg': 30.0,     # final approach: heading error above this -> turn on the spot first
    'pass_radius': 0.06,           # m; this close and the goal is behind us -> we are on it: DONE
    'approach_pause_s': 0.0,       # s; stand still once at approach_dist (sharp marker fix); < 10 s rule
    'goal_slow_dist': 0.8,         # m; below this distance, drive at v_slow
    'goal_ignore_radius': 0.35,    # m; lidar points this close to the goal are the duck, not an obstacle
    'cmd_vel_topic': '/cmd_vel',
    'safe_distance': 0.5,
    'half_width': 0.2,
    'fov_deg': 30.0,
    'side_start_deg': 10.0,
    'side_limit_deg': 45.0,
    'v_max': 0.2,
    'v_slow': 0.1,
    'v_turn': 0.0,
    'omega_max': 0.5,
    'theta_avoid_deg': 45.0,
    'theta_tol_deg': 5.0,
    'e_min': 0.4,
    'pass_min': 0.5,
    'clear_ticks': 3,
    'near_dist': 1.5,
    'ramp': 1.0,
    'pose_max_age': 0.5,
    'wait_anchor_s': 8.0,          # s; stand still this long at the start for the first marker fix (< 10 s rule)
    'stall_s': 4.0,                # s; commanded standstill this long (not DONE) -> spin and re-plan (10 s rule)
    'avoid_max_m': 1.2,            # m; SIDESTEP longer than this (PASS: + pass_min) -> back to CRUISE, re-plan
    'robot_half_length': 0.125,    # m; footprint for the last-resort brake ...
    'robot_half_width': 0.115,     # m (rover 23 cm wide, 25 cm long)
    'brake_margin': 0.05,          # m; ... no lidar point within the footprint + this ...
    'brake_time': 0.5,             # s; ... over the next brake_time s of driving, else v = 0
    'obstacle_inflation': 0.12,    # m; = detection_node obstacle_inflation (the histogram's discs)
    'park_clearance': 0.115,        # m; robot centre <-> inflated obstacle edge: the rover fits here
    'park_radius_max': 1.0,        # m; target occupied: look for a free spot this far around it
    'park_memory_s': 20.0,         # s; lidar points near the target are remembered this long (cleared when seen free)
    'lidar_x': 0.04,               # m; lidar in front of base_link (URDF)
    'lidar_yaw_deg': 90.0,         # deg; scan angle 0 = robot +90 deg (URDF)
    'park_stop_dist': 0.08,        # m; a parking spot counts as reached this close (the target itself: stop_dist)
    'park_decide_m': 1.5,          # m; choose the parking spot only this close to the target (map filled in)
    'park_body_m': 0.18,           # m; another rover = disc of this radius around the middle of its lidar group
                                  #    (0.17 half diagonal of 25x23 cm + 0.01 for the centre estimate)
    'park_rover_max_m': 0.35,      # m; lidar groups up to this long are ONE rover (its lidar, servo, antennas)
    'park_static_box': [-4.40, 4.40, -2.80, 2.90],  # m; lidar points outside this box = goal / barrier / edge box ...
    'park_static_m': 0.05,         # m; ... small discs (not rovers)
    'park_point_m': 0.17,          # m; longer groups (barrier, box, merged rovers): a disc this big at every point
    'creep': True,                 # last creep_start_m to a parking spot: slow, raw-lidar footprint check, no avoidance
    'creep_start_m': 0.7,          # m
    'creep_v': 0.08,               # m/s
    'creep_w': 0.4,                # rad/s
    'creep_margin': 0.05,          # m; + obstacle_inflation around every lidar point
    'creep_plan': True,            # creep follows a planned path past the other rovers (false = straight line)
    'creep_look_s': 0.5,           # s; creep: each command is checked this far ahead
    'safety_look_s': 0.8,          # s; same for every other command (safety filter, faster driving)
    'creep_block_s': 1.0,          # s; blocked this long: DONE if <= 15 cm from the spot, else the next spot
    'park_side_m': 0.15,           # m; a spot on the other side of the target (from the current one) must be this much better
    'fix_stop_dist': 1.0,          # m; near the target with no marker used for > 1 s ...
    'look_s': 8.0,                 # s; a stand-still look lasts at most this (no marker) ... (0 = no looks)
    'look_min_s': 1.5,             # s; ... and at least this
    'look_dist': 0.7,              # m; one look on the way, this far before the target
    'look_max': 2,                 # looks at the goal before DONE; the second one only if the first one moved us ...
    'look_again_m': 0.10,          # m; ... this far (field 30 Nov: 3 looks with 2-5 cm between them = 18 s)
    'still_max_s': 7.0,            # s; a look ends when we have been standing still this long (rule: 10 s)
    'fix_stop_every_s': 10.0,      # s; ... a look, at most this often
    'park_switch_m': 0.08,         # m; change the chosen spot only for one this much closer to the target
    'search_turn_deg': 60.0,       # still no fix after wait_anchor_s: turn on the spot in steps of this ...
    'search_pause_s': 1.5,         # ... standing still this long after each step (sharp images) ...
    'search_max_s': 22.0,          # ... for this long (about one full turn) ...; 0 = off
    'explore_m': 1.0,              # ... then drive this far towards open space (avoidance on) and look again
    'k_theta': 1.5,
    'k_e': 1.0,
    'rate': 10.0,
}

def plan_path(start, goal, discs, radii, need, need_goal, cell=0.03, half=1.3):
    """Shortest way for the robot centre from start to goal past discs (A* on a 3 cm grid around the goal).

    need: required distance from the centre to every disc edge; within 10 cm of the goal need_goal is
    enough; cells within 10 cm of the start are allowed as long as they are no tighter than the start.
    Returns [(x, y), ...] (start .. goal) or None (no way, or the start is outside the grid)."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    n = int(round(2 * half / cell)) + 1
    axis = (np.arange(n) - n // 2) * cell
    gx, gy = np.meshgrid(goal[0] + axis, goal[1] + axis, indexing='ij')
    s = tuple(np.round((start - goal) / cell).astype(int) + n // 2)
    g = (n // 2, n // 2)
    if not (0 <= s[0] < n and 0 <= s[1] < n):
        return None
    clear = np.full((n, n), np.inf)
    for (cx, cy), r in zip(discs, radii):
        clear = np.minimum(clear, np.hypot(gx - cx, gy - cy) - r)
    ok = clear >= need
    ok |= (np.hypot(gx - goal[0], gy - goal[1]) <= 0.10) & (clear >= need_goal - 0.015)
    ok |= (np.hypot(gx - start[0], gy - start[1]) <= 0.10) & (clear >= min(clear[s], need))
    ok[s] = True
    if not ok[g]:
        return None
    extra = np.clip((need + 0.08 - clear) / 0.08, 0.0, 1.0)      # a bit of room is better than none
    moves = [(i, j, math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    best, came, heap = {s: 0.0}, {}, [(0.0, s)]
    while heap:
        f, c = heapq.heappop(heap)
        if c == g:
            path = [c]
            while path[-1] in came:
                path.append(came[path[-1]])
            return [(float(gx[p]), float(gy[p])) for p in reversed(path)]
        for i, j, d in moves:
            q = (c[0] + i, c[1] + j)
            if not (0 <= q[0] < n and 0 <= q[1] < n) or not ok[q]:
                continue
            cost = best[c] + d * (1.0 + extra[q])
            if cost < best.get(q, math.inf) - 1e-9:
                best[q], came[q] = cost, c
                heapq.heappush(heap, (cost + math.hypot(q[0] - g[0], q[1] - g[1]), q))
    return None
