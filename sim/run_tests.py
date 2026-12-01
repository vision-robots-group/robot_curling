#!/usr/bin/env python3
"""Batch curling runs in Gazebo, scored against the simulator's truth (terminal 2, after `robot_mode`).

Gazebo must be running (sim/gazebo.sh, terminal 1). For every scenario:
  1. teleport the rover, the obstacle rovers and the duck (/sim/reset -> sim_bridge.py)
  2. start the WHOLE stack with tools/run_mac.sh --sim --yes (the same launcher as on the rover)
  3. watch /sim/ground_truth until the agent says DONE (or timeout), then stop the stack
  4. score: final distance rover centre <-> target, localization error, time, minimum clearance to
     obstacles / marker boxes / barriers / goal posts (< 0 = collision), longest standstill (rule: 10 s)

  sim/run_tests.py                                # all scenarios in sim/scenarios.yaml
  sim/run_tests.py --only narrow_gap_front,wall   # some of them (comma list, prefix match)
  sim/run_tests.py --random 20 --seed 1           # 20 random scenarios (start, target, blocking rovers)
  sim/run_tests.py --repeat 3 --viewer            # each 3x, Rerun viewer on
  extra launcher options after --: sim/run_tests.py -- --no-pan --vmax 0.4
Results: logs/sim_<timestamp>/results.csv + summary.txt (+ the stack's logs per run).
"""
import argparse
import csv
import json
import math
import os
import random
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIELD = json.load(open(os.path.join(HERE, 'generated', 'field.json')))
TARGETS = {k: tuple(v) for k, v in FIELD['targets'].items()}
RHL, RHW = FIELD['rover_footprint']           # rover half length / half width
STILL_V, STILL_W = 0.01, 0.03                 # m/s, rad/s: below this the rover "does not move"


# ---- geometry -------------------------------------------------------------------------------
def rect(cx, cy, yaw, hl, hw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[cx + c * dx - s * dy, cy + s * dx + c * dy] for dx, dy in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))])


def _seg_point(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def _overlap(P, Q):
    for poly in (P, Q):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-e[1], e[0]])
            a, b = P @ n, Q @ n
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


def poly_dist(P, Q):
    """Distance between two convex polygons; -0.01 when they overlap."""
    if _overlap(P, Q):
        return -0.01
    d = min(_seg_point(p, Q[i], Q[(i + 1) % len(Q)]) for p in P for i in range(len(Q)))
    return min(d, min(_seg_point(q, P[i], P[(i + 1) % len(P)]) for q in Q for i in range(len(P))))


def static_shapes():
    """(name, polygon | (x, y, r) circle) of everything the rover may not touch, except obstacle rovers."""
    out = []
    h = FIELD['box_size'] / 2
    for mid, b in FIELD['marker_boxes'].items():
        out.append((f'marker box {mid}', rect(b['centre'][0], b['centre'][1], b['yaw'], h, h)))
    bl, bw = FIELD['barrier_size']
    for x, y, along_x in FIELD['barriers']:
        out.append(('barrier', rect(x, y, 0.0 if along_x else math.pi / 2, bl / 2, bw / 2)))
    for x, y, r in FIELD['goal_posts']:
        out.append(('goal post', (x, y, r)))
    return out


STATIC = static_shapes()


def clearance(x, y, yaw, obstacles):
    """Smallest gap (m) between the rover and anything, and what it is."""
    me = rect(x, y, yaw, RHL, RHW)
    best = (math.inf, '')
    for k, (ox, oy, oh) in enumerate(obstacles):
        best = min(best, (poly_dist(me, rect(ox, oy, math.radians(oh), RHL, RHW)), f'rover {k}'))
    for name, shape in STATIC:
        if isinstance(shape, tuple):
            px, py, r = shape
            if math.hypot(px - x, py - y) > r + 0.5:
                continue
            inside = all((me[(i + 1) % 4][0] - me[i][0]) * (py - me[i][1]) - (me[(i + 1) % 4][1] - me[i][1]) * (px - me[i][0]) >= 0
                         for i in range(4))
            d = -0.01 if inside else min(_seg_point(np.array([px, py]), me[i], me[(i + 1) % 4]) for i in range(4)) - r
        else:
            if np.linalg.norm(shape.mean(0) - [x, y]) > 1.5:
                continue
            d = poly_dist(me, shape)
        best = min(best, (d, name))
    return best


# ---- random scenarios -----------------------------------------------------------------------
def random_scenarios(n, seed):
    rng = random.Random(seed)
    xmin, xmax, ymin, ymax = FIELD['field_lines']
    out = []
    while len(out) < n:
        goal = rng.choice(list(TARGETS))
        gx, gy = TARGETS[goal]
        sx, sy = rng.uniform(-4.2, -3.0), rng.uniform(ymin + 0.4, ymax - 0.4)
        to_goal = math.degrees(math.atan2(gy - sy, gx - sx))
        sh = rng.uniform(-180, 180) if rng.random() < 0.3 else to_goal + rng.uniform(-45, 45)
        kind = rng.choices(['free', 'single', 'pair', 'wall', 'guard', 'occupied'], [1, 2, 3, 2, 3, 2])[0]
        d = math.hypot(gx - sx, gy - sy)
        ux, uy = (gx - sx) / d, (gy - sy) / d          # along the path
        nx, ny = -uy, ux                                # across
        across = math.degrees(math.atan2(ny, nx))
        obs = []
        if kind == 'single':
            t = rng.uniform(0.35, 0.8) * d
            obs = [(sx + ux * t + nx * rng.uniform(-0.15, 0.15), sy + uy * t + ny * rng.uniform(-0.15, 0.15), rng.uniform(-180, 180))]
        elif kind == 'occupied':           # a rover on the target, maybe more around it
            obs = [(gx + rng.uniform(-0.05, 0.05), gy + rng.uniform(-0.05, 0.05), rng.uniform(-180, 180))]
            for _ in range(rng.choice([0, 1, 2])):
                a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.33, 0.5)
                obs.append((gx + r * math.cos(a), gy + r * math.sin(a), rng.uniform(-180, 180)))
        elif kind in ('pair', 'guard', 'wall'):
            t = d - rng.uniform(0.55, 0.9) if kind == 'guard' else rng.uniform(0.35, 0.75) * d
            gap = rng.uniform(0.08, 0.20) if kind == 'wall' else rng.uniform(0.10, 0.45)
            count = 3 if kind == 'wall' else 2
            off = rng.uniform(-0.2, 0.2)
            step = 2 * RHW + gap               # rovers side by side, facing along the path
            for k in range(count):
                c = off + (k - (count - 1) / 2) * step
                obs.append((sx + ux * t + nx * c, sy + uy * t + ny * c, across - 90 + rng.uniform(-10, 10)))
        ok = True
        for k, (ox, oy, oh) in enumerate(obs):
            # inside the lines, away from the start and the target, not in a marker box / barrier / other rover
            if not (xmin + 0.2 < ox < xmax - 0.2 and ymin + 0.2 < oy < ymax - 0.2):
                ok = False
            if math.hypot(ox - sx, oy - sy) < 0.8 or (kind != 'occupied' and poly_dist(
                    rect(ox, oy, math.radians(oh), RHL, RHW), rect(gx, gy, 0, 0.001, 0.001)) < 0.3):
                ok = False
            if clearance(ox, oy, math.radians(oh), obs[:k])[0] < 0.03:
                ok = False
        if ok and clearance(sx, sy, math.radians(sh), obs)[0] < 0.1:
            ok = False
        if not ok:
            continue
        name = f'r{seed}_{len(out):02d}_{kind}_{goal}'
        out.append(dict(name=name, start=[round(sx, 2), round(sy, 2), round(sh)], goal=goal,
                        obstacles=[[round(a, 3), round(b, 3), round(c)] for a, b, c in obs]))
    return out


# ---- the monitor node -----------------------------------------------------------------------
class Monitor(Node):
    def __init__(self):
        super().__init__('sim_run_tests', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.reset_pub = self.create_publisher(String, '/sim/reset', 10)
        self.create_subscription(String, '/sim/reset_done', self.on_done, 10)
        self.create_subscription(Odometry, '/sim/ground_truth', self.on_truth, 10)
        self.create_subscription(PoseStamped, '/field_pose', self.on_est, 10)
        self.create_subscription(Log, '/rosout', self.on_log, 100)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.done_ids = set()
        self.clear_run()

    def clear_run(self):
        self.truth = None          # (t, x, y, yaw, v, w)
        self.est = None            # (t, x, y, yaw, frame)
        self.done_t = None
        self.events = []
        self.anchor_t = None
        self.agent_state = 'CRUISE'
        self.est_path = []

    def t(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_done(self, msg):
        self.done_ids.add(json.loads(msg.data).get('id'))

    def on_truth(self, msg):
        p, tw = msg.pose.pose, msg.twist.twist
        yaw = 2 * math.atan2(p.orientation.z, p.orientation.w)
        self.truth = (self.t(), p.position.x, p.position.y, yaw, math.hypot(tw.linear.x, tw.linear.y), tw.angular.z)

    def on_est(self, msg):
        q = msg.pose.orientation
        self.est = (self.t(), msg.pose.position.x, msg.pose.position.y, 2 * math.atan2(q.z, q.w), msg.header.frame_id)
        if msg.header.frame_id == 'map' and self.anchor_t is None:
            self.anchor_t = self.t()
        if msg.header.frame_id == 'map' and (not self.est_path or math.hypot(
                self.est[1] - self.est_path[-1][0], self.est[2] - self.est_path[-1][1]) > 0.02):
            self.est_path.append((self.est[1], self.est[2]))

    def on_log(self, msg):
        if msg.name == 'agent' and '-> DONE' in msg.msg and self.done_t is None:
            self.done_t = self.t()
        if msg.name == 'agent' and ' -> ' in msg.msg:
            self.agent_state = msg.msg.split(' -> ')[-1].split(':')[0].strip()
        if msg.name in ('agent', 'localization') and msg.level >= 20:
            self.events.append((self.t(), msg.name, msg.msg[:160]))

    def spin_for(self, seconds, until=None):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if until is not None and until():
                return True
        return False

    def reset(self, rid, robot, obstacles, duck):
        self.spin_for(1.0, lambda: self.count_subscribers('/sim/reset') > 0)
        self.reset_pub.publish(String(data=json.dumps(dict(id=rid, robot=robot, obstacles=obstacles, duck=duck))))
        return self.spin_for(10.0, lambda: rid in self.done_ids)


def best_possible(goal, obstacles):
    """Closest the rover centre can get to the target without touching an obstacle rover (any heading)."""
    gx, gy = TARGETS[goal]
    rects = [rect(ox, oy, math.radians(oh), RHL, RHW) for ox, oy, oh in obstacles]
    for r in np.arange(0.0, 1.0, 0.01):
        for a in np.linspace(0, 2 * math.pi, max(1, int(2 * math.pi * r / 0.01)), endpoint=False):
            cx, cy = gx + r * math.cos(a), gy + r * math.sin(a)
            for h in (0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
                me = rect(cx, cy, h, RHL, RHW)
                if all(poly_dist(me, q) > 0 for q in rects):
                    return r
    return 1.0


def run_one(mon, sc, rid, args, outdir, extra):
    name, (sx, sy, sh), goal = sc['name'], sc['start'], sc['goal']
    obstacles = [list(o) + [0.0] * (3 - len(o)) for o in sc.get('obstacles', [])]
    gx, gy = TARGETS[goal]
    mon.cmd_pub.publish(Twist())
    if not mon.reset(rid, [sx, sy, sh], obstacles, [gx, gy]):
        return dict(name=name, goal=goal, result='RESET FAILED (is sim_bridge running?)')
    mon.spin_for(1.5)                       # rover settles on the ground, pan-tilt back to 0
    mon.clear_run()
    log_path = os.path.join(outdir, f'{rid:02d}_{name}.log')
    cmd = [os.path.join(REPO, 'tools', 'run_mac.sh'), '--sim', '--yes', '--goal', goal, '--vmax', str(args.vmax)]
    if not args.viewer:
        cmd.append('--no-viewer')
    cmd += extra
    logf = open(log_path, 'w')
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    t_start = mon.t()
    try:
        result, agent_t, path, longest_still, min_clear, min_what, hit = watch(mon, proc, log_path, obstacles, args, t_start)
    finally:
        stop_stack(proc)
        logf.close()
    mon.cmd_pub.publish(Twist())
    row = score(mon, sc, obstacles, result, agent_t, path, longest_still, min_clear, min_what, t_start, log_path)
    if hit:
        row['hit'] = f"{hit['what']} at ({hit['x']:+.2f}, {hit['y']:+.2f}) t={hit['t']} s in {hit['state']}"
    try:
        plot_run(log_path[:-4] + '.png', sc, obstacles, path, mon.est_path, row, hit)
    except Exception as ex:                  # a plot must never stop the batch
        print(f'    (no plot: {ex})')
    return row


def watch(mon, proc, log_path, obstacles, args, t_start):
    agent_t = None
    path, still_since, longest_still = [], None, 0.0
    min_clear, min_what = math.inf, ''
    hit = None
    result = 'timeout'
    while True:
        rclpy.spin_once(mon, timeout_sec=0.05)
        now = mon.t()
        if proc.poll() is not None:
            result = 'stack exited'
            break
        if agent_t is None:
            with open(log_path) as f:
                if 'starting agent' in f.read():
                    agent_t = now
        if mon.truth is not None:
            _, x, y, yaw, v, w = mon.truth
            if not path or math.hypot(x - path[-1][0], y - path[-1][1]) > 0.02:
                path.append((x, y))
            c, what = clearance(x, y, yaw, obstacles)
            if c < min_clear:
                min_clear, min_what = c, what
            if c <= 0 and hit is None:
                hit = dict(t=round(now - t_start, 1), x=round(x, 2), y=round(y, 2), what=what, state=mon.agent_state)
            if agent_t is not None and mon.done_t is None:
                if v < STILL_V and abs(w) < STILL_W:
                    still_since = now if still_since is None else still_since
                    longest_still = max(longest_still, now - still_since)
                else:
                    still_since = None
        if mon.done_t is not None and now - mon.done_t > 2.0:
            result = 'done'
            break
        if agent_t is not None and now - agent_t > args.timeout:
            break
        if agent_t is None and now - t_start > args.timeout:
            result = 'agent never started'
            break
    return result, agent_t, path, longest_still, min_clear, min_what, hit


def stop_stack(proc):
    """run_mac.sh stops the agent first (zero /cmd_vel), then everything else."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(25)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def score(mon, sc, obstacles, result, agent_t, path, longest_still, min_clear, min_what, t_start, log_path):
    name, (sx, sy, sh), goal = sc['name'], sc['start'], sc['goal']
    gx, gy = TARGETS[goal]
    row = dict(name=name, goal=goal, start=f'{sx:+.2f} {sy:+.2f} {sh:+.0f}', obstacles=len(obstacles), result=result)
    best = best_possible(goal, obstacles) if obstacles else 0.0
    if best > 0:
        row['best_possible_cm'] = round(100 * best, 1)     # target occupied: this is the floor
    if mon.truth is not None:
        _, x, y, yaw, _, _ = mon.truth
        row.update(final_err_cm=round(100 * math.hypot(gx - x, gy - y), 1), true_x=round(x, 3), true_y=round(y, 3))
        if mon.est is not None and mon.est[4] == 'map':
            _, ex, ey, eyaw, _ = mon.est
            row.update(loc_err_cm=round(100 * math.hypot(ex - x, ey - y), 1),
                       heading_err_deg=round(math.degrees(math.atan2(math.sin(eyaw - yaw), math.cos(eyaw - yaw))), 1),
                       est_to_goal_cm=round(100 * math.hypot(gx - ex, gy - ey), 1))
    if agent_t is not None and mon.done_t is not None:
        row['time_s'] = round(mon.done_t - agent_t, 1)
    if mon.anchor_t is not None:
        row['anchor_s'] = round(mon.anchor_t - t_start, 1)
    row.update(min_clear_cm=round(100 * min_clear, 1), closest=min_what, collision=min_clear <= 0,
               longest_still_s=round(longest_still, 1),
               path_m=round(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])), 2))
    with open(log_path, 'a') as f:
        f.write('\n# events (sim time)\n' + '\n'.join(f'{t:.1f} {n}: {m}' for t, n, m in mon.events) + '\n')
        f.write('# result ' + json.dumps(row) + '\n')
    return row


def plot_run(png, sc, obstacles, path, est_path, row, hit):
    """Top view of one run: field, marker boxes, rovers, true path (blue), localization (orange)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    fig, ax = plt.subplots(figsize=(10, 6.8))
    ax.set_facecolor((0.35, 0.55, 0.25))
    x0, x1, y0, y1 = FIELD['field_lines']
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], 'w-', lw=1)
    ax.plot([0, 0], [y0, y1], 'w-', lw=1)
    for name, shape in STATIC:
        if isinstance(shape, tuple):
            ax.add_patch(Circle(shape[:2], shape[2], color='w'))
        else:
            ax.add_patch(Polygon(shape, color='k' if 'marker' in name else (0.75, 0.15, 0.12)))
    for k, (ox, oy, oh) in enumerate(obstacles):
        ax.add_patch(Polygon(rect(ox, oy, math.radians(oh), RHL, RHW), color=(0.3, 0.3, 0.6)))
        ax.text(ox, oy, str(k), color='w', ha='center', va='center', fontsize=7)
    for name, (tx, ty) in TARGETS.items():
        ax.plot(tx, ty, 'o', ms=5, mfc='none', mec='yellow')
    gx, gy = TARGETS[sc['goal']]
    ax.plot(gx, gy, '*', ms=14, color='yellow', mec='k')
    if est_path:
        e = np.array(est_path)
        ax.plot(e[:, 0], e[:, 1], '-', color='orange', lw=1, label='localization')
    if path:
        p = np.array(path)
        ax.plot(p[:, 0], p[:, 1], '-', color='deepskyblue', lw=1.6, label='true path')
        if 'true_x' in row:
            ax.add_patch(Polygon(rect(p[-1][0], p[-1][1], 0, RHL, RHW), fill=False, ec='deepskyblue'))
    sx, sy, sh = sc['start']
    ax.arrow(sx, sy, 0.35 * math.cos(math.radians(sh)), 0.35 * math.sin(math.radians(sh)), width=0.03, color='w')
    if hit:
        ax.plot(hit['x'], hit['y'], 'rx', ms=14, mew=3)
    ax.set_xlim(-5.0, 5.0)
    ax.set_ylim(-3.5, 3.6)
    ax.set_aspect('equal')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title(f"{row['name']}: {row.get('result')}, final {row.get('final_err_cm', '?')} cm, loc err "
                 f"{row.get('loc_err_cm', '?')} cm, closest {row.get('min_clear_cm', '?')} cm ({row.get('closest', '')})"
                 + (f"\nCOLLISION: {row.get('hit')}" if hit else ''), fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=90)
    plt.close(fig)


def summarise(rows):
    done_all = [r for r in rows if r.get('result') == 'done' and 'final_err_cm' in r]
    done = [r for r in done_all if 'best_possible_cm' not in r]          # target free
    occ = [r for r in done_all if 'best_possible_cm' in r]               # target (partly) occupied
    errs = np.array([r['final_err_cm'] for r in done]) if done else np.array([])
    loc = np.array([r['loc_err_cm'] for r in done if 'loc_err_cm' in r])
    lines = [f'{len(rows)} runs: {len(done_all)} reached DONE, '
             f'{sum(1 for r in rows if r.get("collision"))} with a collision, '
             f'{sum(1 for r in rows if r.get("longest_still_s", 0) >= 10)} stood still >= 10 s before DONE']
    if len(errs):
        lines.append(f'final distance to the target (free target, DONE): mean {errs.mean():.1f} cm, '
                     f'median {np.median(errs):.1f} cm, max {errs.max():.1f} cm ({len(errs)} runs)')
    if occ:
        ex = np.array([r['final_err_cm'] - r['best_possible_cm'] for r in occ])
        lines.append(f'target occupied ({len(occ)} runs): ended {ex.mean():.1f} cm (mean), {ex.max():.1f} cm (max) '
                     'further than the closest possible spot')
    if len(loc):
        lines.append(f'localization error at the end: mean {loc.mean():.1f} cm, max {loc.max():.1f} cm')
    clear = [r['min_clear_cm'] for r in rows if 'min_clear_cm' in r and r.get('obstacles')]
    if clear:
        lines.append(f'closest approach in runs with obstacles: min {min(clear):.1f} cm, mean {np.mean(clear):.1f} cm')
    return '\n'.join(lines)


def main():
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:
        extra = argv[argv.index('--') + 1:]
        argv = argv[:argv.index('--')]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenarios', default=os.path.join(HERE, 'scenarios.yaml'))
    ap.add_argument('--only', help='comma list of scenario names (prefix match)')
    ap.add_argument('--random', type=int, default=0, help='N random scenarios instead of the file')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--timeout', type=float, default=120.0, help='sim seconds from the agent start (default 120)')
    ap.add_argument('--vmax', type=float, default=0.3)
    ap.add_argument('--viewer', action='store_true', help='open the Rerun viewer for every run')
    ap.add_argument('--list', action='store_true', help='only print the scenarios')
    a = ap.parse_args(argv)

    if a.random:
        scenarios = random_scenarios(a.random, a.seed)
    else:
        with open(a.scenarios) as f:
            scenarios = yaml.safe_load(f)['scenarios']
    if a.only:
        keys = a.only.split(',')
        scenarios = [s for s in scenarios if any(s['name'].startswith(k) for k in keys)]
    if a.list or not scenarios:
        for s in scenarios:
            print(f"{s['name']:32s} start {s['start']}  goal {s['goal']:20s} obstacles {s.get('obstacles', [])}")
        return

    domain = os.environ.get('SIM_DOMAIN', os.environ.get('VAR_SIM_DOMAIN', '99'))
    if domain == os.environ.get('VAR_GROUP_ID', '18'):
        sys.exit(f'refusing: domain {domain} is the rover\'s')
    os.environ.update(ROS_DOMAIN_ID=domain, ROS_LOCALHOST_ONLY='1')
    outdir = os.path.join(REPO, 'logs', 'sim_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'scenarios.yaml'), 'w') as f:
        yaml.safe_dump({'scenarios': scenarios}, f, sort_keys=False)
    print(f'[run_tests] domain {domain}, {len(scenarios)} scenarios x {a.repeat}, results in {outdir}')

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # Ctrl-C: we still stop the stack + rover
    mon = Monitor()
    if not mon.spin_for(10.0, lambda: mon.truth is not None):
        sys.exit('no /sim/ground_truth: start Gazebo first (terminal 1: sim_mode, then sim/gazebo.sh)')
    rows, fields = [], ['name', 'goal', 'start', 'obstacles', 'result', 'final_err_cm', 'best_possible_cm', 'loc_err_cm', 'heading_err_deg',
                        'est_to_goal_cm', 'time_s', 'anchor_s', 'min_clear_cm', 'closest', 'collision',
                        'longest_still_s', 'path_m', 'true_x', 'true_y', 'hit']
    csv_path = os.path.join(outdir, 'results.csv')
    try:
        rid = 0
        for rep in range(a.repeat):
            for sc in scenarios:
                rid += 1
                print(f'[run_tests] {rid}: {sc["name"]} (goal {sc["goal"]}, start {sc["start"]}, '
                      f'{len(sc.get("obstacles", []))} obstacles) ...', flush=True)
                row = run_one(mon, sc, rid, a, outdir, extra)
                rows.append(row)
                print('    ' + '  '.join(f'{k}={row[k]}' for k in fields[4:] if k in row), flush=True)
                with open(csv_path, 'w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
                    w.writeheader()
                    w.writerows(rows)
    except KeyboardInterrupt:
        print('\n[run_tests] interrupted')
    finally:
        mon.cmd_pub.publish(Twist())
        s = summarise(rows)
        with open(os.path.join(outdir, 'summary.txt'), 'w') as f:
            f.write(s + '\n')
        print('\n' + s + f'\n[run_tests] {csv_path}')
        mon.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
