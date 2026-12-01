#!/usr/bin/env python3
"""Is the gyro usable? Guided test (Mac, robot_mode, rover bringup running, run_mac.sh NOT running).

  python3 tools/field/imu_check.py            # turn 90 deg left by hand (or teleop) when asked
  python3 tools/field/imu_check.py --turn 180

1. Keep the rover STILL 4 s: the offset ("bias") is measured, as localization does at the start.
2. Turn it by --turn degrees to the LEFT (counter-clockwise seen from above), at any speed, and stop.
   Lift it slightly or use teleop (j/l); put a tape line on the floor to see the real angle.
3. Read: the gyro angle should be close to the real angle (within ~5 deg for 90). The wheel odometry
   angle is printed raw and x odom_turn_scale (what localization uses if the gyro is frozen).

It only listens.
"""
import argparse
import math
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--turn', type=float, default=90.0, help='degrees you will turn it (left = positive)')
    ap.add_argument('--seconds', type=float, default=25.0, help='time to turn and stop')
    ap.add_argument('--odom-scale', type=float, default=0.42, help='config.yaml odom_turn_scale')
    a = ap.parse_args()
    rclpy.init()
    n = rclpy.create_node('imu_check')
    gyro, odom = [], []

    def stamp(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        return t if t > 0 else time.time()
    n.create_subscription(Imu, '/imu/data_raw', lambda m: gyro.append((stamp(m), m.angular_velocity.z)),
                          qos_profile_sensor_data)
    n.create_subscription(Odometry, '/odom', lambda m: odom.append((stamp(m), m.twist.twist.angular.z)),
                          qos_profile_sensor_data)

    def spin(seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(n, timeout_sec=0.02)

    print('1/2  keep the rover STILL (4 s) ...', flush=True)
    spin(4.0)
    if len(gyro) < 10:
        print(f'only {len(gyro)} IMU messages in 4 s: the IMU is not arriving (bringup running? Wi-Fi?)')
        return
    z = np.array([v for _, v in gyro])
    bias = float(z.mean())
    print(f'     IMU {len(gyro) / 4:.0f} Hz, offset {bias:+.4f} rad/s, values while still: '
          f'{len(np.unique(np.round(z, 6)))} different (1 = coarse gyro, normal), spread {np.ptp(z):.4f}')
    gyro.clear()
    odom.clear()
    print(f'2/2  now turn it {a.turn:+.0f} deg LEFT and stop ({a.seconds:.0f} s) ...', flush=True)
    g_ang = o_ang = 0.0
    gi = oi = 0
    end = time.time() + a.seconds
    last_print = 0.0
    while time.time() < end:
        spin(0.1)
        for k in range(max(gi, 1), len(gyro)):
            dt = gyro[k][0] - gyro[k - 1][0]
            if 0 < dt < 0.5:
                g_ang += (gyro[k][1] - bias) * dt
        gi = len(gyro)
        for k in range(max(oi, 1), len(odom)):
            dt = odom[k][0] - odom[k - 1][0]
            if 0 < dt < 0.5:
                o_ang += odom[k][1] * dt
        oi = len(odom)
        if time.time() - last_print > 1.0:
            last_print = time.time()
            print(f'     gyro {math.degrees(g_ang):+7.1f} deg   wheels raw {math.degrees(o_ang):+7.1f} deg   '
                  f'wheels x{a.odom_scale} {math.degrees(o_ang) * a.odom_scale:+7.1f} deg', flush=True)
    g, o = math.degrees(g_ang), math.degrees(o_ang)
    print(f'\nresult for a real turn of {a.turn:+.0f} deg:')
    print(f'  gyro (offset removed): {g:+.1f} deg  -> error {g - a.turn:+.1f} deg '
          + ('OK' if abs(g - a.turn) < 0.08 * abs(a.turn) + 3 else 'WRONG: check sign/scale, or frozen'))
    if abs(g) < 1.0 and abs(o) > 20:
        print('  the gyro did not move while the wheels turned: FROZEN -> restart bringup / power-cycle')
    if abs(o) > 5:
        print(f'  wheels: raw {o:+.1f} deg, real/raw = {a.turn / o:.2f} (use this as odom_turn_scale)')
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
