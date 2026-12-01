#!/usr/bin/env python3
"""Rover health check (Mac, after `robot_mode`): is every topic the stack needs arriving, fast enough?

  tools/field/health.py           one check (5 s)
  tools/field/health.py --watch   every 10 s

Also a FROZEN gyro (the same value while the wheels turn; standing still the same value is normal,
the gyro is coarse) and a weak battery. Read-only: publishes nothing.
"""
import argparse
import math
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Imu, JointState, LaserScan
from std_msgs.msg import Float32

CHECKS = [  # topic, type, min Hz, what it is, fix
    ('/scan', LaserScan, 5, 'lidar', 'tab rover:bringup'),
    ('/odom', Odometry, 10, 'wheel odometry', 'tab rover:bringup'),
    ('/imu/data_raw', Imu, 10, 'IMU (gyro)', 'tab rover:bringup'),
    ('/ugv/joint_states', JointState, 5, 'pan-tilt angles', 'tab rover:bringup'),
    ('/image_rect/compressed', CompressedImage, 5, 'pan-tilt camera', 'tab rover:camera'),
    ('/oak/rgb/image_raw/compressed', CompressedImage, 5, 'OAK camera', 'tab rover:oak'),
]


def check(node, seconds):
    got = {t: [] for t, *_ in CHECKS}
    gyro, volt, wheels = [], [], []
    subs = []
    for topic, typ, *_ in CHECKS:
        def cb(msg, topic=topic):
            got[topic].append(time.time())
            if topic == '/imu/data_raw':
                gyro.append(msg.angular_velocity.z)
            if topic == '/odom':
                wheels.append(msg.twist.twist.angular.z)
        subs.append(node.create_subscription(typ, topic, cb, qos_profile_sensor_data))
    subs.append(node.create_subscription(Float32, '/voltage', lambda m: volt.append(m.data), 10))
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    for s in subs:
        node.destroy_subscription(s)

    ok_all = True
    print(f'\n=== rover health {time.strftime("%H:%M:%S")} ===')
    for topic, _, need, what, fix in CHECKS:
        t = got[topic]
        hz = len(t) / seconds
        gap = max(np.diff(t)) if len(t) > 1 else math.inf
        ok = hz >= need and gap < 1.0
        note = ''
        if not t:
            note = f'NOTHING: start {fix}'
        elif not ok:
            note = f'too slow / gaps up to {gap:.1f} s (Wi-Fi?)'
        if topic == '/imu/data_raw' and len(gyro) > 10:
            spread = float(np.ptp(gyro))
            turning = len(wheels) > 5 and float(np.max(np.abs(wheels))) > 0.4
            if turning and spread < 1e-6:
                ok, note = False, (f'gyro FROZEN: {gyro[-1]:+.3f} rad/s while the wheels turn: restart {fix} '
                                   '(Ctrl+C, up, Enter); still frozen: power-cycle the rover')
            else:
                note = note or (f'gyro offset {np.mean(gyro):+.3f} rad/s (subtracted at start)'
                                + ('' if turning else ', same value standing still is normal; '
                                   'turning test: tools/field/imu_check.py'))
        ok_all &= ok
        print(f'{"OK " if ok else "BAD"}  {what:16s} {topic:32s} {hz:5.1f} Hz  {note}')
    if volt:
        v = volt[-1]
        print(f'{"OK " if v >= 10.5 else "BAD"}  {"battery":16s} {"/voltage":32s} {v:5.1f} V   '
              + ('' if v >= 10.5 else 'charge it (sensors OFF before plugging the charger)'))
    print('ALL OK: tools/run_mac.sh can start' if ok_all else 'NOT READY: fix the BAD lines first')
    return ok_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--watch', action='store_true', help='repeat every 10 s')
    ap.add_argument('--seconds', type=float, default=5.0)
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node('rover_health_check')
    try:
        while True:
            check(node, a.seconds)
            if not a.watch:
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
