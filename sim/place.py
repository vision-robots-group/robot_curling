#!/usr/bin/env python3
"""Move / read the rover and the obstacle rovers in Gazebo (sim/gazebo.sh must be running).

Typed positions:
  sim/place.py --robot -3.5 1.0 0                          # x y heading_deg (field frame)
  sim/place.py --obstacles "2.45 0.26 0; 2.45 -0.26 0"    # other rovers: x y [heading]; "" = none
  sim/place.py --duck penalty_mark                         # or: --duck "3.1 0.2"
By mouse (Gazebo window):
  sim/place.py --bench          # the 6 spare rovers in a row just outside the barrier (y = -4.75), easy to grab
  ... drag them onto the field in Gazebo (T = move, R = rotate) ...
  sim/place.py --show           # where everything is now (field frame)
  sim/place.py --save my_case --goal penalty_mark    # store it in sim/scenarios.yaml (sim/run_tests.py --only my_case)
               (save BEFORE running: the start is where our rover is now; or add --start X Y HEADING)
Rovers on the bench / far away are ignored by --show/--save. Stop tools/run_mac.sh before moving OUR rover
(localization does not expect it to jump); the other rovers may be moved at any time, also while driving.
"""
import argparse
import json
import os
import sys
import time

import rclpy
from std_msgs.msg import String

HERE = os.path.dirname(os.path.abspath(__file__))
FIELD = json.load(open(os.path.join(HERE, 'generated', 'field.json')))
BENCH_Y = -4.75                      # outside the barriers (y ~ -4.0): out of the lidar's sight
ON_FIELD = (-4.6, 4.6, -3.6, 3.6)    # obstacles inside this box count as "placed"


def bench():
    return [[-2.5 + 1.0 * k, BENCH_Y, 90.0] for k in range(int(FIELD['n_obstacles']))]


def ask(node, topic, answer_topic, req, timeout=10.0):
    """Publish a JSON request, wait for the answer with the same id."""
    got = []
    pub = node.create_publisher(String, topic, 10)
    node.create_subscription(String, answer_topic, lambda m: got.append(json.loads(m.data)), 10)
    end = time.time() + 5
    while pub.get_subscription_count() == 0 and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    pub.publish(String(data=json.dumps(req)))
    end = time.time() + timeout
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
        for g in got:
            if g.get('id') == req['id']:
                return g
    return None


def on_field(pose):
    return pose is not None and ON_FIELD[0] <= pose[0] <= ON_FIELD[1] and ON_FIELD[2] <= pose[1] <= ON_FIELD[3]


def save(name, goal, where):
    """Append the current layout to sim/scenarios.yaml (text append: keeps the comments)."""
    path = os.path.join(HERE, 'scenarios.yaml')
    if f'- name: {name}\n' in open(path).read():
        sys.exit(f'a scenario called {name} exists already in {path}: choose another name')
    r = where['robot']
    gx, gy = FIELD['targets'][goal]
    if ((r[0] - gx) ** 2 + (r[1] - gy) ** 2) ** 0.5 < 1.5:
        print(f'WARNING: our rover is {((r[0] - gx) ** 2 + (r[1] - gy) ** 2) ** 0.5:.2f} m from {goal}: the scenario '
              'starts where the rover is NOW. Saved after a run? Then the start is where it ENDED. Save before '
              'running, or give the start: --start X Y HEADING')
    obs = [o for o in where['obstacles'] if on_field(o)]
    with open(path, 'a') as f:
        f.write(f'\n  - name: {name}            # placed by hand in Gazebo ({time.strftime("%d %b %H:%M")})\n'
                f'    start: [{r[0]:.2f}, {r[1]:.2f}, {r[2]:.0f}]\n'
                f'    goal: {goal}\n'
                f'    obstacles: [{", ".join(f"[{o[0]:.2f}, {o[1]:.2f}, {o[2]:.0f}]" for o in obs)}]\n')
    print(f'saved "{name}" in {path}: start {r}, goal {goal}, {len(obs)} rovers\n'
          f'run it again any time:  sim/run_tests.py --only {name}  (add --viewer to watch it in Rerun)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--robot', nargs=3, type=float, metavar=('X', 'Y', 'HEADING'))
    ap.add_argument('--obstacles', help='"x y [heading]; x y [heading]; ..."')
    ap.add_argument('--duck', help='target name or "x y"')
    ap.add_argument('--bench', action='store_true', help='all spare rovers in a row outside the barrier')
    ap.add_argument('--show', action='store_true', help='print where everything is now')
    ap.add_argument('--save', metavar='NAME', help='store the current layout as a scenario')
    ap.add_argument('--goal', default='penalty_mark', help='target of the saved scenario')
    ap.add_argument('--start', nargs=3, type=float, metavar=('X', 'Y', 'HEADING'),
                    help='start of the saved scenario (default: where our rover is now)')
    a = ap.parse_args()
    req = {'id': int(time.time() * 1000) % 1000000000}
    if a.robot:
        req['robot'] = a.robot
    if a.bench:
        req['obstacles'] = bench()
    if a.obstacles is not None:
        req['obstacles'] = [[float(v) for v in o.split()] for o in a.obstacles.split(';') if o.strip()]
        req['obstacles'] += bench()[len(req['obstacles']):]    # the unused ones wait on the bench
    if a.duck:
        targets = FIELD['targets']
        req['duck'] = targets[a.duck] if a.duck in targets else [float(v) for v in a.duck.split()]
    if a.save and a.goal not in FIELD['targets']:
        ap.error(f'--goal must be one of {", ".join(FIELD["targets"])}')
    if len(req) == 1 and not (a.show or a.save):
        ap.error('nothing to do: give --robot, --obstacles, --duck, --bench, --show or --save')

    domain = os.environ.get('SIM_DOMAIN', os.environ.get('VAR_SIM_DOMAIN', '99'))
    if domain == os.environ.get('VAR_GROUP_ID', '18'):
        sys.exit(f"refusing: domain {domain} is the rover's")
    os.environ.update(ROS_DOMAIN_ID=domain, ROS_LOCALHOST_ONLY='1')
    rclpy.init()
    node = rclpy.create_node('sim_place')
    ok = True
    try:
        if len(req) > 1:
            res = ask(node, '/sim/reset', '/sim/reset_done', req)
            ok = bool(res and res.get('ok'))
            print('placed' if ok else 'no answer from sim_bridge: is sim/gazebo.sh running (same SIM_DOMAIN)?')
        if ok and (a.show or a.save):
            where = ask(node, '/sim/where', '/sim/where_done', {'id': req['id'] + 1})
            if where is None:
                print('no answer from sim_bridge: is sim/gazebo.sh running (same SIM_DOMAIN)? '
                      '(after updating sim_bridge.py, restart sim/gazebo.sh once)')
                ok = False
            else:
                r = where['robot']
                print(f'our rover: x {r[0]:+.2f}  y {r[1]:+.2f}  heading {r[2]:+.0f} deg')
                placed = [o for o in where['obstacles'] if on_field(o)]
                for k, o in enumerate(placed):
                    print(f'rover {k + 1}:   x {o[0]:+.2f}  y {o[1]:+.2f}  heading {o[2]:+.0f} deg')
                print(f'({len(where["obstacles"]) - len(placed)} spare rovers off the field)')
                print('as command: sim/place.py --obstacles "'
                      + '; '.join(f'{o[0]:.2f} {o[1]:.2f} {o[2]:.0f}' for o in placed) + '"')
                if a.save:
                    if a.start:
                        where['robot'] = list(a.start)
                    save(a.save, a.goal, where)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
