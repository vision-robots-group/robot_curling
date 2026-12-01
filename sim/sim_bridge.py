"""Runs next to Gazebo (sim_env): what the rover's own software does, plus test helpers.

  /ugv/pt_cmd (JointState, from localization) -> pan-tilt servo: the set point moves at the servo
      speed, a velocity motor on each joint (/sim/pt_vel) follows it, the measured joint angles
      (/sim/pt_joint_states) go out on /ugv/joint_states (like the rover's joint_state_publisher)
  /sim/odom_raw (Gazebo wheel odometry) -> /odom with the SIGN of the speed: the plugin reports |v|, so reversing
      counted as driving forward (30 Nov: 30-40 cm localization error); the real rover's /odom is signed
  /sim/reset  (std_msgs/String, JSON) -> teleport rover, obstacle rovers and duck, pan back to 0:
      {"id": 3, "robot": [x, y, heading_deg], "obstacles": [[x, y, heading_deg], ...], "duck": [x, y]}
      answered on /sim/reset_done with {"id": 3, "ok": true}
  /sim/where  (std_msgs/String, JSON {"id": 4}) -> where everything is now (e.g. after dragging rovers in the
      Gazebo window), answered on /sim/where_done:
      {"id": 4, "robot": [x, y, heading_deg], "obstacles": [[x, y, heading_deg], ...], "duck": [x, y]}
"""
import json
import math
import os

import rclpy
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import GetEntityState, SetEntityState
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from geometry_msgs.msg import Twist

PAN, TILT = 'pt_base_link_to_pt_link1', 'pt_link1_to_pt_link2'
LIMITS = {PAN: (-3.14, 3.14), TILT: (-0.5233333, 1.5707963)}
WHEELS = ['left_up_wheel_link_joint', 'left_down_wheel_link_joint', 'right_up_wheel_link_joint', 'right_down_wheel_link_joint']
FIELD = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'generated', 'field.json')))


class Bridge(Node):
    def __init__(self):
        super().__init__('sim_bridge')
        self.servo_speed = float(self.declare_parameter('servo_speed_rad_s', 3.0).value)
        self.rate = float(self.declare_parameter('rate', 50.0).value)
        self.kp = float(self.declare_parameter('kp', 12.0).value)       # 1/s, motor position gain
        self.ref = {PAN: 0.0, TILT: 0.0}       # servo set point (moves at servo_speed towards target)
        self.target = dict(self.ref)
        self.actual = None                     # measured joint angles from Gazebo
        self.last_t = None
        self.k = 0
        self.motor_pub = self.create_publisher(Twist, '/sim/pt_vel', 10)
        self.js_pub = self.create_publisher(JointState, '/ugv/joint_states', 10)
        self.done_pub = self.create_publisher(String, '/sim/reset_done', 10)
        self.create_subscription(JointState, '/ugv/pt_cmd', self.on_cmd, 10)
        self.create_subscription(JointState, '/sim/pt_joint_states', self.on_joints, 10)
        self.create_subscription(String, '/sim/reset', self.on_reset, 10)
        self.set_state = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.get_state = self.create_client(GetEntityState, '/gazebo/get_entity_state')
        self.where_pub = self.create_publisher(String, '/sim/where_done', 10)
        self.create_subscription(String, '/sim/where', self.on_where, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.odom_last = None
        self.create_subscription(Odometry, '/sim/odom_raw', self.on_odom, 10)
        self.create_timer(1.0 / self.rate, self.step)
        self.get_logger().info('sim bridge: pan-tilt servo + /ugv/joint_states + /sim/reset')

    def on_cmd(self, msg):
        for name, p in zip(msg.name, msg.position):
            if name in self.target and math.isfinite(p):
                lo, hi = LIMITS[name]
                self.target[name] = min(hi, max(lo, float(p)))

    def on_joints(self, msg):
        got = {n: p for n, p in zip(msg.name, msg.position) if n in self.ref}
        if len(got) == 2:
            self.actual = got

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.odom_last is not None:
            s = (p.x - self.odom_last[0]) * math.cos(yaw) + (p.y - self.odom_last[1]) * math.sin(yaw)
            if s < -1e-6:
                m.twist.twist.linear.x = -abs(m.twist.twist.linear.x)
        self.odom_last = (p.x, p.y)
        self.odom_pub.publish(m)

    def step(self):
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        dt = 0.0 if self.last_t is None else max(0.0, min(0.1, t - self.last_t))
        self.last_t = t
        rate = {}
        for j in self.ref:
            step = self.servo_speed * dt
            move = max(-step, min(step, self.target[j] - self.ref[j]))
            self.ref[j] += move
            ff = move / dt if dt > 0 else 0.0
            act = self.actual[j] if self.actual else self.ref[j]
            lim = 1.5 * self.servo_speed
            rate[j] = max(-lim, min(lim, ff + self.kp * (self.ref[j] - act)))
        cmd = Twist()                                   # left joint = pan, right joint = tilt
        cmd.linear.x = (rate[PAN] + rate[TILT]) / 2
        cmd.angular.z = (rate[TILT] - rate[PAN]) / 2
        self.motor_pub.publish(cmd)
        self.k += 1
        if self.k % 2 == 0:
            pos = self.actual or self.ref
            js = JointState()
            js.header.stamp = now.to_msg()
            js.name = [PAN, TILT] + WHEELS
            js.position = [float(pos[PAN]), float(pos[TILT])] + [0.0] * len(WHEELS)
            self.js_pub.publish(js)

    # ---- teleport ------------------------------------------------------------------------
    def _entity(self, name, x, y, yaw=0.0, z=0.0):
        s = EntityState()
        s.name, s.reference_frame = name, 'world'
        s.pose.position.x, s.pose.position.y, s.pose.position.z = float(x), float(y), float(z)
        s.pose.orientation.z, s.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return s

    def on_reset(self, msg):
        try:
            req = json.loads(msg.data)
        except ValueError:
            self.get_logger().error(f'/sim/reset: not JSON: {msg.data!r}')
            return
        states = []
        if 'robot' in req:
            x, y, h = req['robot']
            states.append(self._entity('curling_rover', x, y, math.radians(h), 0.01))
            self.target = {PAN: 0.0, TILT: 0.0}    # the rover is restarted with the camera forward
        if 'obstacles' in req:
            obs = req['obstacles']
            for k in range(int(FIELD['n_obstacles'])):
                if k < len(obs):
                    ox, oy, oh = (list(obs[k]) + [0.0])[:3]
                    states.append(self._entity(f'obstacle_{k}', ox, oy, math.radians(oh)))
                else:
                    states.append(self._entity(f'obstacle_{k}', FIELD['park'][0] + 0.5 * k, FIELD['park'][1]))
        if 'duck' in req:
            d = req['duck'] or FIELD['park']
            states.append(self._entity('duck', d[0], d[1], math.pi))
        if not self.set_state.wait_for_service(timeout_sec=5.0):
            self.get_logger().error('no /gazebo/set_entity_state: is gzserver running with the curling world?')
            return
        pending = {'n': len(states), 'ok': True}

        def done(fut):
            pending['n'] -= 1
            res = fut.result()
            pending['ok'] = pending['ok'] and res is not None and res.success
            if pending['n'] == 0:
                self.done_pub.publish(String(data=json.dumps({'id': req.get('id'), 'ok': pending['ok']})))
        if not states:
            self.done_pub.publish(String(data=json.dumps({'id': req.get('id'), 'ok': True})))
        for s in states:
            r = SetEntityState.Request()
            r.state = s
            self.set_state.call_async(r).add_done_callback(done)


    def on_where(self, msg):
        try:
            req = json.loads(msg.data)
        except ValueError:
            req = {}
        names = ['curling_rover', 'duck'] + [f'obstacle_{k}' for k in range(int(FIELD['n_obstacles']))]
        if not self.get_state.wait_for_service(timeout_sec=5.0):
            self.get_logger().error('no /gazebo/get_entity_state: is gzserver running with the curling world?')
            return
        poses = {}

        def done(fut, name):
            res = fut.result()
            if res is not None and res.success:
                p, q = res.state.pose.position, res.state.pose.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                poses[name] = [round(p.x, 3), round(p.y, 3), round(math.degrees(yaw), 1)]
            else:
                poses[name] = None
            if len(poses) == len(names):
                out = {'id': req.get('id'), 'robot': poses['curling_rover'],
                       'duck': poses['duck'][:2] if poses['duck'] else None,
                       'obstacles': [poses[n] for n in names[2:]]}
                self.where_pub.publish(String(data=json.dumps(out)))
        for name in names:
            r = GetEntityState.Request()
            r.name, r.reference_frame = name, 'world'
            self.get_state.call_async(r).add_done_callback(lambda f, n=name: done(f, n))


def main():
    rclpy.init()
    node = Bridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
