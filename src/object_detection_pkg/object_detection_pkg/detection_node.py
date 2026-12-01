import math

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from object_detection_pkg.lidar_subscribers import LidarSubscriber
from object_detection_pkg.depth_camera_subscriber import DepthCameraSubscriber



class DetectionNode(Node):
    def __init__(self, sensors, safe_distance=1.0, danger_zone_factor=1.2):
        super().__init__('detection_node')
        self.sensors = sensors
        self.safe_distance = self.positive_param('safe_distance', safe_distance)
        self.danger_zone = self.safe_distance * self.positive_param('danger_zone_factor', danger_zone_factor) # margin to look for objects a bit further as well since robot is moving
        self.robot_width = 0.255 + 0.01# 255mm + 0.01 margin
        # a gap must be wider than robot_width + gap_margin to stay open (lidar noise, steering error)
        self.gap_margin = float(self.declare_parameter('gap_margin', 0.10).value)
        # other rovers: the lidar plane passes over their chassis and hits only their lidar / camera mast
        # (bags: 1-11 cm wide fragments of a 25 cm rover). Every reading is grown to a disc of this
        # radius, so the hidden body counts as an obstacle. 0 = raw readings.
        self.obstacle_inflation = float(self.declare_parameter('obstacle_inflation', 0.0).value)
        # tghe depth cam reports forward depth; lidar reports radial dist
        self.is_depth = isinstance(sensors, DepthCameraSubscriber)
        self.publisher = self.create_publisher( Float32MultiArray, 'obj_detect', 10 )
        self.timer = self.create_timer(0.1, self.send_hist)
        
        hist_fov_deg = self.positive_param('hist_fov_deg', 120.0)
        bin_width_deg = self.positive_param('bin_width_deg', 5.0)

        bin_count = hist_fov_deg / bin_width_deg

        if bin_count < 1 or not math.isclose( bin_count, round(bin_count), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError( 'hist_fov_deg must be divisible by bin_width_deg' )

        self.fov = math.radians(hist_fov_deg / 2)
        self.bin_width = math.radians(bin_width_deg)

        self.get_logger().info(
            f'Histogram: total FOV={hist_fov_deg:g} deg, '
            f'bin width={bin_width_deg:g} deg, '
            f'bins={round(bin_count)}'
        )

    def positive_param(self, name, default):
        value = float(self.declare_parameter(name, float(default)).value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be positive, got {value}')
        return value

    def make_histogram(self, distances, angles):
        count = round(2 * self.fov / self.bin_width)
        values = [math.nan] * count
        centers = [ -self.fov + (i + 0.5) * self.bin_width for i in range(count) ]

        for d, a in zip(distances, angles):
            # we ignore empty / invalid readings
            if not math.isfinite(d) or d <= 0:
                continue
            if not math.isfinite(a):
                continue

            # norm angles to [-pi, pi].
            a = math.atan2(math.sin(a), math.cos(a))
            inflate = getattr(self, 'obstacle_inflation', 0.0)
            if abs(a) > self.fov + (math.pi / 6 if inflate > 0 else 0.0):
                continue
            # the depth cam provides forward depth Z but we want to publish radial distance r
            if self.is_depth:
                cosine = math.cos(a)
                if cosine <= 1e-6: continue
                d /= cosine
                if not math.isfinite(d): continue

            if inflate > 0:
                self.inflate_reading(values, centers, d, a, inflate)
                continue

            index = min( int((a + self.fov) / self.bin_width), count - 1)

            # nearest reading in each angular bin
            if not math.isfinite(values[index]) or d < values[index]:
                values[index] = float(d)

        return list(zip(values, centers))

    def inflate_reading(self, values, centers, d, a, r):
        """Reading (d, a) as a disc of radius r: every bin whose ray meets the disc gets the distance
        along the ray to the disc's edge (if nearer than what it has)."""
        half = math.asin(min(1.0, r / d)) if d > r else math.pi / 2
        i0 = max(0, int((a - half + self.fov) / self.bin_width))
        i1 = min(len(values) - 1, int((a + half + self.fov) / self.bin_width))
        for i in range(i0, i1 + 1):
            off = max(-half, min(half, centers[i] - a))        # the bin's closest ray into the disc
            lateral = d * math.sin(off)
            along = d * math.cos(off) - math.sqrt(max(0.0, r * r - lateral * lateral))
            along = max(along, 0.01)
            if not math.isfinite(values[i]) or along < values[i]:
                values[i] = along

    def point(self, distance, angle):
        return (
            distance * math.sin(angle),
            distance * math.cos(angle)
        )

    def fill_small_gaps(self, front):
        # postprocessing
        # we define consecutive close bins to belong to the same object
        objects = []

        for index, (distance, _) in enumerate(front):
            if not math.isfinite(distance):
                continue
            if distance >= self.danger_zone:
                continue

            if objects and objects[-1][-1] == index - 1: # processing only objects that are dangerous
                objects[-1].append(index)
            else:
                objects.append([index])

        # boundaries of neighboring objects
        for left, right in zip(objects, objects[1:]):
            left_index = left[-1]
            right_index = right[0]

            left_distance, left_angle = front[left_index]
            right_distance, right_angle = front[right_index]

            # the objects end somewhere INSIDE their edge bins: measure from the bin edges facing the
            # gap (bin centres made a 5 deg bin up to ~9 cm wider at 1 m), and the robot needs a margin
            left_x, left_y = self.point(left_distance, left_angle + self.bin_width / 2)
            right_x, right_y = self.point(right_distance, right_angle - self.bin_width / 2)

            gap = math.hypot(right_x - left_x, right_y - left_y) # dist btw 2 objs

            if gap <= self.robot_width + self.gap_margin: # too narrow for the robot (+ margin): one object
                distance = min(left_distance, right_distance)

                for index in range(left_index + 1, right_index):
                    _, angle = front[index]
                    front[index] = (distance, angle)

        return front

    def send_hist(self):
        distances = self.sensors.read()
        angles = self.sensors.get_angles()

        if (distances is None or angles is None or len(distances) != len(angles)):
            status = getattr(self.sensors, 'status', 'unknown')
            self.get_logger().warn(f'No sensor data ({status})', throttle_duration_sec=1.0 )

            # we publish unknown bins instead of implying a clear path
            distances, angles = [], []

        front = self.make_histogram(distances, angles)
        front = self.fill_small_gaps(front)

        self.publish_histogram(front)

    def publish_histogram(self, front):
        msg = Float32MultiArray()

        # Rows are bins and columns are [distance, angle]
        msg.layout.dim = [
            MultiArrayDimension(label='bins', size=len(front), stride=len(front)*2),
            MultiArrayDimension(label='distance_m_angle_rad', size=2, stride=2),
        ]
        msg.data = [float(value) for distance, angle in front for value in (distance, angle)]

        self.publisher.publish(msg)


def _run(sensor_class, args=None):
    rclpy.init(args=args)

    sensor = sensor_class()
    detector = DetectionNode(sensor)

    executor = SingleThreadedExecutor()

    for node in (detector, sensor):
        executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()

        for node in (detector, sensor):
            node.destroy_node()

        rclpy.try_shutdown()


def main(args=None):
    _run(LidarSubscriber, args)


def main_depth(args=None):
    _run(DepthCameraSubscriber, args)


if __name__ == '__main__':
    main()