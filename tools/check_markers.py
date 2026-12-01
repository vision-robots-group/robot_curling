#!/usr/bin/env python3
"""Static accuracy check of the marker cameras (robot STANDING STILL, pan-tilt NOT moving).

  tools/run_mac.sh --no-pan --no-agent          # terminal 1: drivers' detectors, pan-tilt fixed forward
  python3 tools/check_markers.py                # terminal 2: no pose needed (lidar + camera vs camera)
  python3 tools/check_markers.py --x -3.2 --y 0 --heading 0   # + expected values from a KNOWN spot

It only LISTENS. Per camera and marker: measured distance/angle (mean, noise), and
  - lidar: the lidar range in the same direction (the tag boxes are in the lidar plane) = the true
    distance, so  camera/lidar  is that camera's distance scale (should be 1.00 +- 0.03)
  - both cameras on the SAME marker: the angle difference pan-tilt - OAK. The OAK is fixed to the
    body (reference); the difference is the pan-tilt's mounting offset -> new bearing_offset_deg
  - with --x/--y/--heading: expected distance/angle from the marker map and the error
How to read it:
  - one camera wrong on every marker (e.g. x0.74)   -> its calibration (camera_info, marker_size_m)
  - one marker wrong for BOTH cameras + lidar right  -> that marker's map position
  - angle pan-tilt - OAK not ~0                      -> bearing_offset_deg (printed)
"""
import argparse
import json
import math
import os
import time

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from robot_interfaces.msg import DetectionArray
from sensor_msgs.msg import LaserScan

try:
    from control_localization_pkg.localization import lidar_distance
except ImportError:      # not built yet: no lidar column
    lidar_distance = None

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TOPICS = {'/detected_markers_pt': 'pan-tilt', '/detected_markers_oak': 'OAK'}


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--x', type=float, help='robot centre x on the field [m] (optional)')
    p.add_argument('--y', type=float, help='robot centre y on the field [m]')
    p.add_argument('--heading', type=float, default=0.0, help='robot heading [deg], 0 = towards +x')
    p.add_argument('--seconds', type=float, default=10.0)
    p.add_argument('--config', default=os.path.join(REPO, 'config.yaml'))
    args, ros_args = p.parse_known_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    loc = cfg['localization']['ros__parameters']
    pt_offset = float(cfg['marker_detector']['ros__parameters'].get('bearing_offset_deg', 0.0))
    markers = {}
    for key, xy in json.loads(loc['marker_map']).items():
        markers.setdefault(int(key.rsplit(':', 1)[1]), np.array(xy, float))
    known = args.x is not None and args.y is not None
    robot, heading = (np.array([args.x, args.y]) if known else None), math.radians(args.heading)

    rclpy.init(args=ros_args)
    node = Node('check_markers')
    data, scan = {}, [None]

    def on_scan(m):
        r = np.asarray(m.ranges, float)
        r[~np.isfinite(r) | (r < m.range_min) | (r > m.range_max)] = np.nan
        scan[0] = (r, m.angle_min, m.angle_increment)

    def on_det(m, n):
        for d in m.detections:
            lid = math.nan
            if scan[0] is not None and lidar_distance is not None:
                v = lidar_distance(scan[0][0], scan[0][1], scan[0][2], d.dist, d.theta,
                                   float(loc.get('lidar_x', 0.04)), math.radians(float(loc.get('lidar_yaw_deg', 90.0))))
                lid = math.nan if v is None else v
            data.setdefault((n, int(d.id)), []).append((d.dist, d.theta, lid))
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    for topic, name in TOPICS.items():
        node.create_subscription(DetectionArray, topic, lambda m, n=name: on_det(m, n), 10)
    where = f'robot at ({args.x:+.2f}, {args.y:+.2f}) heading {args.heading:+.0f} deg' if known else 'no pose given'
    print(f'listening {args.seconds:.0f} s, {where}; keep the robot and the pan-tilt STILL ...')
    end = time.time() + args.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()

    if not data:
        print('no detections: are the detectors running (run_mac.sh --no-pan --no-agent) and markers in view?')
        return
    print(f'\n{"camera":9s} {"marker":6s} {"n":>4s} | {"distance":>15s} {"lidar":>7s} {"cam/lidar":>9s} | {"angle":>14s}'
          + (f' | {"exp. dist":>9s} {"error":>7s} {"exp. angle":>10s} {"error":>7s}' if known else ''))
    rows, scales = {}, {}
    for (cam, mid) in sorted(data, key=lambda k: (list(TOPICS.values()).index(k[0]), k[1])):
        a = np.array(data[(cam, mid)])
        d, t, lid = a[:, 0], a[:, 1], a[:, 2]
        t_mean = math.atan2(np.sin(t).mean(), np.cos(t).mean())
        rows[(cam, mid)] = (d.mean(), t_mean)
        lid_ok = lid[np.isfinite(lid) & (np.abs(lid - d) <= np.maximum(0.3, 0.4 * lid))]
        lid_txt, ratio_txt = f'{"-":>7s}', f'{"-":>9s}'
        if len(lid_ok) >= 3:
            ratio = d.mean() / float(np.median(lid_ok))
            scales.setdefault(cam, []).append((ratio, mid))
            lid_txt, ratio_txt = f'{np.median(lid_ok):6.3f}m', f'x{ratio:8.3f}'
        line = (f'{cam:9s} #{mid:<5d} {len(a):4d} | {d.mean():6.3f} ± {d.std():.3f}m {lid_txt} {ratio_txt} | '
                f'{math.degrees(t_mean):+6.1f} ± {math.degrees(t.std()):.1f}°')
        if known and mid in markers:
            delta = markers[mid] - robot
            d_exp, t_exp = float(np.hypot(*delta)), wrap(math.atan2(delta[1], delta[0]) - heading)
            line += (f' | {d_exp:8.3f}m {d.mean() - d_exp:+6.3f}m {math.degrees(t_exp):+9.1f}° '
                     f'{math.degrees(wrap(t_mean - t_exp)):+6.1f}°')
        print(line)

    print('\nsummary:')
    for cam in TOPICS.values():
        if cam in scales:
            r = np.array([v for v, _ in scales[cam]])
            verdict = 'OK' if abs(r.mean() - 1) < 0.04 else ('TOO SHORT' if r.mean() < 1 else 'TOO LONG')
            print(f'  {cam:9s} distance / lidar = x{r.mean():.3f}  ({", ".join(f"#{m}: x{v:.3f}" for v, m in scales[cam])})'
                  f'  -> {verdict}' + ('' if verdict == 'OK' else
                                     '  (camera_info resolution or marker_size_m; localization corrects it with the lidar)'))
        elif any(k[0] == cam for k in rows):
            print(f'  {cam:9s} no lidar check (box not in the lidar plane / not in view / /scan missing)')
    both = sorted(m for (c, m) in rows if c == 'pan-tilt' and ('OAK', m) in rows)
    if both:
        diffs = [math.degrees(wrap(rows[('pan-tilt', m)][1] - rows[('OAK', m)][1])) for m in both]
        dd = [rows[('pan-tilt', m)][0] - rows[('OAK', m)][0] for m in both]
        print(f'  same marker in both cameras: {", ".join(f"#{m}: angle pan-tilt - OAK {a:+.1f}°, distance {b:+.2f} m" for m, a, b in zip(both, diffs, dd))}')
        new = pt_offset + float(np.mean(diffs))
        print(f'  -> pan-tilt bearing_offset_deg: now {pt_offset:.1f}, set it to {new:.1f} in config.yaml '
              '(marker_detector), only if the pan-tilt was NOT moving (run_mac.sh --no-pan)')
    else:
        print('  no marker seen by BOTH cameras: put one marker straight ahead (1-2.5 m) for the angle offset')


if __name__ == '__main__':
    main()
