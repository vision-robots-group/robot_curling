"""Generate the Gazebo (Classic 11) curling field and rover from config.yaml + tools/field_model.py.

Writes sim/generated/ (rebuilt on every start, not in git):
  field.png, field.dae        turf with the white lines (field_model.lines), 10.4 x 7.4 m
  tag_<id>.png, tag_<id>.dae  white paper with a tag36h11 tag, black square = marker_size_m
  rover_obstacle meshes       other rovers = the UGV Rover meshes (lidar sees the real shape)
  curling.world               field, 6 marker boxes (marker_map), barriers, goals, duck,
                              N parked obstacle rovers, gazebo_ros_state (teleport service)
  curling_rover.urdf          ugv_rover.urdf + sensors/plugins (same frames + topics as the rover):
                                /scan (LD19-like, frame base_lidar_link, turned 90 deg as on the rover)
                                /imu/data_raw (gyro bias + noise), /odom (wheel encoders, skid-steer)
                                pan-tilt camera 640x480, fx~197 (= the rover's rectified /image_rect)
                                  on /pt/image_raw, frame pt_camera_link, pan/tilt joints MOVE (/sim/pt_vel)
                                OAK RGB 1280x720, fx~913 on /oak/rgb/image_raw, frame oak_rgb_camera_optical_frame
                                /sim/ground_truth (true pose, nav_msgs/Odometry, frame world)
  config_sim.yaml             config.yaml + use_sim_time + the sim image topics

usage: python3 sim/make_sim.py [--config config.yaml] [--obstacles 6]
"""
import argparse
import importlib.util
import json
import math
import os
import struct
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
GEN = os.path.join(HERE, 'generated')

ROVER_FOOTPRINT = (0.125, 0.1275)   # half length, half width (base_link mesh 0.246 x 0.23, measured width 0.255)
N_OBSTACLES = 6
PARK = (0.0, -30.0)                 # unused obstacles wait here (outside the barriers, out of lidar range)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fm = _load(os.path.join(REPO, 'tools', 'field_model.py'), 'field_model')
TARGETS = _load(os.path.join(REPO, 'src', 'obstacle_avoidance_pkg', 'obstacle_avoidance_pkg', 'utils.py'),
                'agent_utils').TARGETS


def ugv_description_share():
    """ugv_description: from ament (sim_mode) or the course's sim workspace."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory('ugv_description')
    except Exception:
        p = os.path.expanduser('~/var_course/sim/ugv_ws/install/ugv_description/share/ugv_description')
        if os.path.isdir(p):
            return p
        raise SystemExit('ugv_description not found: run sim_mode (builds in ~/var_course/sim/ugv_ws)')


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    loc = cfg['localization']['ros__parameters']
    markers = {}
    for key, xy in json.loads(loc['marker_map']).items():
        markers.setdefault(int(key.rsplit(':', 1)[1]), tuple(float(v) for v in xy))
    tag_size = float(cfg['marker_detector']['ros__parameters'].get('marker_size_m', 0.1402))
    return cfg, markers, tag_size


# ---- small math ----------------------------------------------------------------------------
def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_rpy(m):
    p = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    if abs(m[2, 0]) < 0.999999:
        return math.atan2(m[2, 1], m[2, 2]), p, math.atan2(m[1, 0], m[0, 0])
    return math.atan2(-m[1, 2], m[1, 1]), p, 0.0          # gimbal lock: put it all in roll


def tf(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    t = np.eye(4)
    t[:3, :3] = rpy_matrix(*rpy)
    t[:3, 3] = xyz
    return t


def pose_str(t):
    r, p, y = matrix_rpy(t[:3, :3])
    return ' '.join(f'{v:.6f}' for v in (*t[:3, 3], r, p, y))


def floats(s, n=3):
    return [float(v) for v in s.split()] if s else [0.0] * n


# ---- textured quads (COLLADA): explicit UVs, so the tags are never mirrored -------------------
def write_quad_dae(path, corners, normal, texture):
    uid = os.path.splitext(os.path.basename(path))[0]   # unique ids: Gazebo caches materials by name
    """corners: 4 points (bottom-left, bottom-right, top-right, top-left of the image, as seen from
    the side the normal points to); texture: png file name next to the .dae."""
    pos = ' '.join(f'{v:.6f}' for c in corners for v in c)
    nrm = ' '.join(f'{v:.6f}' for v in normal)
    dae = f'''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_images><image id="{uid}_img"><init_from>{texture}</init_from></image></library_images>
  <library_effects><effect id="{uid}_fx"><profile_COMMON>
    <newparam sid="surf"><surface type="2D"><init_from>{uid}_img</init_from></surface></newparam>
    <newparam sid="samp"><sampler2D><source>surf</source></sampler2D></newparam>
    <technique sid="common"><lambert>
      <ambient><color>1 1 1 1</color></ambient>
      <diffuse><texture texture="samp" texcoord="UVMap"/></diffuse>
    </lambert></technique>
  </profile_COMMON></effect></library_effects>
  <library_materials><material id="{uid}_mat"><instance_effect url="#{uid}_fx"/></material></library_materials>
  <library_geometries><geometry id="{uid}_quad"><mesh>
    <source id="pos"><float_array id="pos-a" count="12">{pos}</float_array>
      <technique_common><accessor source="#pos-a" count="4" stride="3">
        <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
      </accessor></technique_common></source>
    <source id="nrm"><float_array id="nrm-a" count="3">{nrm}</float_array>
      <technique_common><accessor source="#nrm-a" count="1" stride="3">
        <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
      </accessor></technique_common></source>
    <source id="uv"><float_array id="uv-a" count="8">0 0 1 0 1 1 0 1</float_array>
      <technique_common><accessor source="#uv-a" count="4" stride="2">
        <param name="S" type="float"/><param name="T" type="float"/>
      </accessor></technique_common></source>
    <vertices id="verts"><input semantic="POSITION" source="#pos"/></vertices>
    <triangles material="m" count="2">
      <input semantic="VERTEX" source="#verts" offset="0"/>
      <input semantic="NORMAL" source="#nrm" offset="1"/>
      <input semantic="TEXCOORD" source="#uv" offset="2" set="0"/>
      <p>0 0 0 1 0 1 2 0 2 0 0 0 2 0 2 3 0 3</p>
    </triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="scene"><node id="n">
    <instance_geometry url="#{uid}_quad"><bind_material><technique_common>
      <instance_material symbol="m" target="#{uid}_mat">
        <bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/>
      </instance_material>
    </technique_common></bind_material></instance_geometry>
  </node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
'''
    with open(path, 'w') as f:
        f.write(dae)


def make_field_texture(path, ppm=196):
    cx, cy = fm.CARPET_HALF
    w, h = int(round(2 * cx * ppm)), int(round(2 * cy * ppm))
    # turf: field_model's noisy green, computed on a 2 cm grid and scaled up
    gx, gy = np.meshgrid(np.linspace(-cx, cx, w // 4), np.linspace(cy, -cy, h // 4))
    n = 1.0 + 0.13 * fm._noise(gx, gy, seed=1)
    turf = np.clip(n[..., None] * np.array([70, 112, 44])[None, None, :], 0, 255).astype(np.uint8)
    img = cv2.resize(turf, (w, h), interpolation=cv2.INTER_CUBIC)
    pos, tris, _, _ = fm.lines()
    px = np.stack([(pos[:, 0] + cx) * ppm, (cy - pos[:, 1]) * ppm], axis=1)
    for t in tris:
        cv2.fillConvexPoly(img, np.round(px[t] * 16).astype(np.int32), (226, 232, 232), cv2.LINE_AA, 4)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def make_tag_texture(path, tag_id, tag_size, paper_size, cell_px=24):
    """White paper with the tag36h11 tag in the middle. Returns the paper size (m) that makes the
    black square exactly tag_size (8 cells)."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag_px = 8 * cell_px
    tag = cv2.aruco.generateImageMarker(d, int(tag_id), tag_px, borderBits=1)
    paper_px = int(round(tag_px * paper_size / tag_size / 2)) * 2
    img = np.full((paper_px, paper_px), 255, np.uint8)
    o = (paper_px - tag_px) // 2
    img[o:o + tag_px, o:o + tag_px] = tag
    cv2.imwrite(path, img)
    return paper_px / tag_px * tag_size


# ---- world -------------------------------------------------------------------------------
def material(rgb, a=1.0):
    r, g, b = (c / 255 for c in rgb)
    return (f'<material><ambient>{r:.3f} {g:.3f} {b:.3f} {a}</ambient><diffuse>{r:.3f} {g:.3f} {b:.3f} {a}</diffuse>'
            f'<specular>0.1 0.1 0.1 1</specular></material>')


def box_model(name, pose, size, rgb, collide=True, static=True):
    sx, sy, sz = size
    geo = f'<geometry><box><size>{sx} {sy} {sz}</size></box></geometry>'
    col = f'<collision name="c">{geo}</collision>' if collide else ''
    return (f'<model name="{name}"><static>{str(static).lower()}</static><pose>{pose}</pose><link name="l">'
            f'{col}<visual name="v">{geo}{material(rgb)}</visual></link></model>')


def cylinder(name, xyz, r, length, rpy=(0, 0, 0), rgb=(235, 235, 235)):
    geo = f'<geometry><cylinder><radius>{r}</radius><length>{length}</length></cylinder></geometry>'
    pose = ' '.join(f'{v:.4f}' for v in (*xyz, *rpy))
    return f'<collision name="{name}_c"><pose>{pose}</pose>{geo}</collision><visual name="{name}_v"><pose>{pose}</pose>{geo}{material(rgb)}</visual>'


def goals_model():
    parts = []
    yp, h, d = fm.GOAL_INNER_HALF + fm.GOAL_POST_R, fm.GOAL_HEIGHT, fm.GOAL_DEPTH
    for s in (-1, 1):
        gx = fm.FIELD_LINES[1] if s > 0 else fm.FIELD_LINES[0]
        bx = gx + s * d
        for k, sy in enumerate((-1, 1)):
            parts.append(cylinder(f'post{s}{k}', (gx, sy * yp, h / 2), fm.GOAL_POST_R, h))
            parts.append(cylinder(f'back{s}{k}', (bx, sy * yp, h / 2), 0.015, h))
            parts.append(cylinder(f'side{s}{k}', ((gx + bx) / 2, sy * yp, h), 0.015, d, (0, math.pi / 2, 0)))
        parts.append(cylinder(f'bar{s}', (gx, 0, h), fm.GOAL_POST_R, 2 * yp + 2 * fm.GOAL_POST_R, (math.pi / 2, 0, 0)))
    return f'<model name="goals"><static>true</static><link name="l">{"".join(parts)}</link></model>'


def urdf_links(urdf_path, share, joints=None):
    """Forward kinematics (all joints 0 unless given): {link: 4x4 from base_footprint}, plus the
    visuals [(link, 4x4 pose, mesh uri)]."""
    joints = joints or {}
    root = ET.parse(urdf_path).getroot()
    children = {}
    for j in root.findall('joint'):
        o = j.find('origin')
        xyz = floats(o.get('xyz')) if o is not None else [0, 0, 0]
        rpy = floats(o.get('rpy')) if o is not None else [0, 0, 0]
        a = j.find('axis')
        axis = np.array(floats(a.get('xyz'))) if a is not None else np.array([0, 0, 1.0])
        children.setdefault(j.find('parent').get('link'), []).append(
            (j.find('child').get('link'), tf(xyz, rpy), axis, joints.get(j.get('name'), 0.0)))
    poses = {'base_footprint': np.eye(4)}
    stack = ['base_footprint']
    while stack:
        p = stack.pop()
        for c, t, axis, q in children.get(p, []):
            rot = np.eye(4)
            if q:
                rot[:3, :3] = cv2.Rodrigues(axis / np.linalg.norm(axis) * q)[0]
            poses[c] = poses[p] @ t @ rot
            stack.append(c)
    visuals = []
    for link in root.findall('link'):
        for v in link.findall('visual'):
            m = v.find('geometry/mesh')
            if m is None:
                continue
            o = v.find('origin')
            t = tf(floats(o.get('xyz')) if o is not None else (0, 0, 0), floats(o.get('rpy')) if o is not None else (0, 0, 0))
            uri = m.get('filename').replace('package://ugv_description/', f'file://{share}/')
            visuals.append((link.get('name'), poses[link.get('name')] @ t, uri))
    return poses, visuals


def obstacle_model(name, visuals, rgb):
    parts = []
    for k, (_, t, uri) in enumerate(visuals):
        geo = f'<geometry><mesh><uri>{uri}</uri></mesh></geometry>'
        parts.append(f'<collision name="c{k}"><pose>{pose_str(t)}</pose>{geo}</collision>'
                     f'<visual name="v{k}"><pose>{pose_str(t)}</pose>{geo}{material(rgb)}</visual>')
    return (f'<model name="{name}"><static>true</static><pose>{PARK[0]} {PARK[1]} 0 0 0 0</pose>'
            f'<link name="l">{"".join(parts)}</link></model>')


def duck_model():
    parts = []
    centres, halves, colours, _ = fm.duck(0.0, 0.0, yaw=math.pi)
    for k, (c, hs, col) in enumerate(zip(centres, halves, colours)):
        r = max(hs)
        parts.append(f'<visual name="v{k}"><pose>{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} 0 0 0</pose>'
                     f'<geometry><sphere><radius>{r:.4f}</radius></sphere></geometry>{material(col)}</visual>')
    # visual only: the duck is taken away when the rover gets close, and it is below the lidar
    return f'<model name="duck"><static>true</static><pose>{PARK[0]} {PARK[1]} 0 0 0 0</pose><link name="l">{"".join(parts)}</link></model>'


def make_world(markers, tag_size, share, n_obstacles):
    cx, cy = fm.CARPET_HALF
    field_dae = os.path.join(GEN, 'field.dae')
    make_field_texture(os.path.join(GEN, 'field.png'))
    write_quad_dae(field_dae, [(-cx, -cy, 0.001), (cx, -cy, 0.001), (cx, cy, 0.001), (-cx, cy, 0.001)], (0, 0, 1), 'field.png')
    models = [f'''<model name="field"><static>true</static><link name="l">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
      <visual name="floor"><pose>0 0 -0.002 0 0 0</pose><geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>{material((120, 120, 120))}</visual>
      <visual name="turf"><geometry><mesh><uri>file://{field_dae}</uri></mesh></geometry></visual>
    </link></model>''']
    # marker boxes: black cube behind the tag, white paper + tag on the front face
    for mid, b in fm.marker_boxes(markers, tag_size).items():
        paper = make_tag_texture(os.path.join(GEN, f'tag_{mid}.png'), mid, tag_size, fm.PAPER_SIZE)
        s = paper / 2
        dae = os.path.join(GEN, f'tag_{mid}.dae')
        # quad facing +x in the model frame (image left = -y, as seen from +x)
        write_quad_dae(dae, [(0, -s, -s), (0, s, -s), (0, s, s), (0, -s, s)], (1, 0, 0), f'tag_{mid}.png')
        c, t, yaw = b['centre'], b['tag'], b['yaw']
        models.append(box_model(f'marker_box_{mid}', f'{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} 0 0 {yaw:.6f}',
                                (fm.BOX_SIZE,) * 3, (12, 12, 12)))
        models.append(f'<model name="marker_tag_{mid}"><static>true</static><pose>{t[0]:.4f} {t[1]:.4f} {t[2]:.4f} 0 0 {yaw:.6f}</pose>'
                      f'<link name="l"><visual name="v"><geometry><mesh><uri>file://{dae}</uri></mesh></geometry></visual></link></model>')
    # barriers (jersey profile ~ box: 0.53 m wide at the lidar height, 0.40 m high)
    for k, (x, y, along_x) in enumerate(fm.barrier_layout()):
        yaw = 0.0 if along_x else math.pi / 2
        models.append(box_model(f'barrier_{k}', f'{x:.4f} {y:.4f} 0.2 0 0 {yaw}', (fm.BARRIER_LENGTH, 0.53, 0.40), (196, 38, 32)))
    models.append(goals_model())
    # other rovers (parked; sim/run_tests.py moves them in)
    _, visuals = urdf_links(os.path.join(share, 'urdf', 'ugv_rover.urdf'), share)
    for k in range(n_obstacles):
        models.append(obstacle_model(f'obstacle_{k}', visuals, (40 + 25 * k % 120, 60, 90)))
    models.append(duck_model())
    world = f'''<?xml version="1.0"?>
<sdf version="1.6">
<world name="curling">
  <physics type="ode"><max_step_size>0.001</max_step_size><real_time_factor>1</real_time_factor>
    <real_time_update_rate>1000</real_time_update_rate></physics>
  <scene><ambient>0.55 0.55 0.55 1</ambient><background>0.75 0.8 0.85 1</background><shadows>false</shadows><grid>false</grid></scene>
  <light name="sun" type="directional"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose>
    <diffuse>0.75 0.75 0.75 1</diffuse><specular>0.1 0.1 0.1 1</specular><direction>-0.3 0.2 -0.9</direction></light>
  <gui><camera name="user"><pose>-7.5 -6.5 6.5 0 0.62 0.72</pose></camera></gui>
  <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">
    <ros><namespace>/gazebo</namespace></ros><update_rate>1.0</update_rate></plugin>
  {chr(10).join("  " + m for m in models)}
</world>
</sdf>
'''
    path = os.path.join(GEN, 'curling.world')
    with open(path, 'w') as f:
        f.write(world)
    return path


# ---- rover URDF + Gazebo sensors ------------------------------------------------------------
def optical_sensor_rpy():
    """Sensor pose inside an optical frame (z forward, x right, y down): Gazebo cameras look along +x."""
    want = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)   # columns: sensor x, y, z in the link
    return matrix_rpy(want)


GAZEBO_URDF = '''
  <gazebo reference="base_imu_link">
    <sensor name="imu" type="imu"><always_on>true</always_on><update_rate>50</update_rate>
      <imu><angular_velocity>
        <x><noise type="gaussian"><mean>0</mean><stddev>0.002</stddev><bias_mean>0.003</bias_mean><bias_stddev>0.001</bias_stddev></noise></x>
        <y><noise type="gaussian"><mean>0</mean><stddev>0.002</stddev><bias_mean>0.003</bias_mean><bias_stddev>0.001</bias_stddev></noise></y>
        <z><noise type="gaussian"><mean>0</mean><stddev>0.002</stddev><bias_mean>0.004</bias_mean><bias_stddev>0.002</bias_stddev></noise></z>
      </angular_velocity>
      <linear_acceleration>
        <x><noise type="gaussian"><mean>0</mean><stddev>0.02</stddev></noise></x>
        <y><noise type="gaussian"><mean>0</mean><stddev>0.02</stddev></noise></y>
        <z><noise type="gaussian"><mean>0</mean><stddev>0.02</stddev></noise></z>
      </linear_acceleration></imu>
      <plugin name="imu_plugin" filename="libgazebo_ros_imu_sensor.so">
        <ros><remapping>~/out:=/imu/data_raw</remapping></ros>
        <frame_name>base_imu_link</frame_name><initial_orientation_as_reference>false</initial_orientation_as_reference>
      </plugin>
    </sensor>
  </gazebo>

  <gazebo reference="base_lidar_link">
    <sensor name="ld19" type="ray"><always_on>true</always_on><visualize>false</visualize><update_rate>10</update_rate>
      <pose>0 0 0.03 0 0 0</pose>
      <ray><scan><horizontal><samples>450</samples><resolution>1</resolution>
        <min_angle>-3.14159</min_angle><max_angle>3.12763</max_angle></horizontal></scan>
        <range><min>0.05</min><max>12.0</max><resolution>0.01</resolution></range>
        <noise><type>gaussian</type><mean>0</mean><stddev>0.01</stddev></noise></ray>
      <plugin name="ld19_plugin" filename="libgazebo_ros_ray_sensor.so">
        <ros><remapping>~/out:=/scan</remapping></ros>
        <output_type>sensor_msgs/LaserScan</output_type><frame_name>base_lidar_link</frame_name>
      </plugin>
    </sensor>
  </gazebo>

  <gazebo reference="pt_camera_link">
    <sensor name="pt_camera" type="camera"><always_on>true</always_on><update_rate>{pt_rate}</update_rate>
      <pose>0 0 0 {opt_rpy}</pose>
      <camera name="pt"><horizontal_fov>2.0310</horizontal_fov>
        <image><width>640</width><height>480</height><format>R8G8B8</format></image>
        <clip><near>0.02</near><far>30</far></clip>
        <noise><type>gaussian</type><mean>0</mean><stddev>0.01</stddev></noise></camera>
      <plugin name="pt_camera_driver" filename="libgazebo_ros_camera.so">
        <ros><namespace>/</namespace></ros><camera_name>pt</camera_name><frame_name>pt_camera_link</frame_name>
      </plugin>
    </sensor>
  </gazebo>

  <gazebo reference="3d_camera_link">
    <sensor name="oak_rgb" type="camera"><always_on>true</always_on><update_rate>{oak_rate}</update_rate>
      <camera name="oak"><horizontal_fov>1.2222</horizontal_fov>
        <image><width>1280</width><height>720</height><format>R8G8B8</format></image>
        <clip><near>0.02</near><far>30</far></clip>
        <noise><type>gaussian</type><mean>0</mean><stddev>0.006</stddev></noise></camera>
      <plugin name="oak_camera_driver" filename="libgazebo_ros_camera.so">
        <ros><namespace>/oak</namespace></ros><camera_name>rgb</camera_name>
        <frame_name>oak_rgb_camera_optical_frame</frame_name>
      </plugin>
    </sensor>
  </gazebo>

  <gazebo>
    <plugin name="skid_steer_drive" filename="libgazebo_ros_diff_drive.so">
      <update_rate>50</update_rate>
      <num_wheel_pairs>2</num_wheel_pairs>
      <left_joint>left_up_wheel_link_joint</left_joint><right_joint>right_up_wheel_link_joint</right_joint>
      <left_joint>left_down_wheel_link_joint</left_joint><right_joint>right_down_wheel_link_joint</right_joint>
      <wheel_separation>0.1745</wheel_separation><wheel_separation>0.1745</wheel_separation>
      <wheel_diameter>0.08</wheel_diameter><wheel_diameter>0.08</wheel_diameter>
      <max_wheel_torque>20</max_wheel_torque><max_wheel_acceleration>1.5</max_wheel_acceleration>
      <odometry_source>0</odometry_source>
      <publish_odom>true</publish_odom><publish_odom_tf>true</publish_odom_tf><publish_wheel_tf>false</publish_wheel_tf>
      <command_topic>/cmd_vel</command_topic><odometry_topic>/sim/odom_raw</odometry_topic>
      <odometry_frame>odom</odometry_frame><robot_base_frame>base_footprint</robot_base_frame>
    </plugin>
    <!-- pan-tilt servo: a velocity motor on both joints (diff-drive plugin, left = pan, right = tilt,
         separation 2, diameter 2 -> joint rad/s = v -/+ w); sim_bridge.py closes the position loop -->
    <plugin name="pt_motor" filename="libgazebo_ros_diff_drive.so">
      <ros><remapping>cmd_vel:=/sim/pt_vel</remapping></ros>
      <update_rate>100</update_rate>
      <left_joint>pt_base_link_to_pt_link1</left_joint><right_joint>pt_link1_to_pt_link2</right_joint>
      <wheel_separation>2.0</wheel_separation><wheel_diameter>2.0</wheel_diameter>
      <max_wheel_torque>5</max_wheel_torque><max_wheel_acceleration>0</max_wheel_acceleration>
      <publish_odom>false</publish_odom><publish_odom_tf>false</publish_odom_tf><publish_wheel_tf>false</publish_wheel_tf>
      <odometry_frame>pt_odom</odometry_frame><robot_base_frame>pt_base_link</robot_base_frame>
    </plugin>
    <plugin name="pt_joint_states" filename="libgazebo_ros_joint_state_publisher.so">
      <ros><remapping>joint_states:=/sim/pt_joint_states</remapping></ros><update_rate>50</update_rate>
      <joint_name>pt_base_link_to_pt_link1</joint_name><joint_name>pt_link1_to_pt_link2</joint_name>
    </plugin>
    <plugin name="ground_truth" filename="libgazebo_ros_p3d.so">
      <ros><remapping>odom:=/sim/ground_truth</remapping></ros>
      <body_name>base_footprint</body_name><frame_name>world</frame_name><update_rate>30</update_rate>
    </plugin>
  </gazebo>
'''


def make_rover_urdf(share, pt_rate=20, oak_rate=15):
    root = ET.parse(os.path.join(share, 'urdf', 'ugv_rover.urdf')).getroot()
    root.set('name', 'curling_rover')
    for m in root.iter('mesh'):
        m.set('filename', m.get('filename').replace('package://ugv_description/', f'file://{share}/'))
    # chassis: the mesh reaches 1 mm below the ground (the body would drag): a box 3-12 cm above the ground
    base = next(l for l in root.findall('link') if l.get('name') == 'base_link')
    col = base.find('collision')
    for child in list(col):
        col.remove(child)
    ET.SubElement(col, 'origin', xyz='0 0 -0.005', rpy='0 0 0')
    ET.SubElement(ET.SubElement(col, 'geometry'), 'box', size='0.246 0.23 0.09')
    # wheels: a sphere contact (one clean point) with grip along the rolling direction (fdir1 = forward)
    # and little sideways: a skid-steer rover can only turn when its wheels slide sideways
    for link in root.findall('link'):
        if 'wheel' not in link.get('name'):
            continue
        col = link.find('collision')
        for child in list(col):
            col.remove(child)
        ET.SubElement(col, 'origin', xyz='0 0 0', rpy='0 0 0')
        ET.SubElement(ET.SubElement(col, 'geometry'), 'sphere', radius='0.041')
        root.append(ET.fromstring(f'<gazebo reference="{link.get("name")}"><mu1>1.0</mu1><mu2>0.15</mu2>'
                                  f'<fdir1>1 0 0</fdir1><kp>1e6</kp><kd>100</kd><minDepth>0.001</minDepth></gazebo>'))
    extra = GAZEBO_URDF.format(opt_rpy=' '.join(f'{v:.6f}' for v in optical_sensor_rpy()), pt_rate=pt_rate, oak_rate=oak_rate)
    for el in ET.fromstring(f'<r>{extra}</r>'):
        root.append(el)
    path = os.path.join(GEN, 'curling_rover.urdf')
    ET.ElementTree(root).write(path, encoding='unicode')
    return path


def make_sim_config(cfg, path):
    """config.yaml + simulation overrides (every node on /clock, the sim pan-tilt topics)."""
    cfg = json.loads(json.dumps(cfg))
    cfg['/**'] = {'ros__parameters': {'use_sim_time': True}}
    det = cfg['marker_detector']['ros__parameters']
    det.update(image_topic='/pt/image_raw', camera_info_topic='/pt/camera_info', use_compressed=False,
               bearing_offset_deg=0.0, focal_scale=1.0, stamp_fix=False)   # the simulated cameras are mounted straight
    cfg['localization']['ros__parameters']['lidar_yaw_deg'] = 90.0    # the simulated lidar is mounted straight
    cfg['marker_detector_oak']['ros__parameters'].update(use_compressed=False, bearing_offset_deg=0.0, focal_scale=1.0)
    with open(path, 'w') as f:
        f.write('# GENERATED by sim/make_sim.py from config.yaml: edit config.yaml, not this file\n')
        yaml.safe_dump(cfg, f, sort_keys=False, width=120)


def generate(config=None, n_obstacles=N_OBSTACLES):
    os.makedirs(GEN, exist_ok=True)
    config = config or os.path.join(REPO, 'config.yaml')
    cfg, markers, tag_size = load_config(config)
    share = ugv_description_share()
    world = make_world(markers, tag_size, share, n_obstacles)
    urdf = make_rover_urdf(share)
    make_sim_config(cfg, os.path.join(GEN, 'config_sim.yaml'))
    with open(os.path.join(GEN, 'field.json'), 'w') as f:      # for sim/run_tests.py (clearance)
        json.dump(dict(markers={str(k): v for k, v in markers.items()},
                       marker_boxes={str(k): dict(centre=b['centre'], yaw=b['yaw']) for k, b in fm.marker_boxes(markers, tag_size).items()},
                       box_size=fm.BOX_SIZE, barriers=fm.barrier_layout(), barrier_size=[fm.BARRIER_LENGTH, 0.53],
                       goal_posts=goal_posts(), rover_footprint=ROVER_FOOTPRINT, targets=TARGETS,
                       n_obstacles=n_obstacles, park=PARK, field_lines=fm.FIELD_LINES), f, indent=1)
    return world, urdf


def goal_posts():
    """(x, y, radius) of every goal post the rover could hit."""
    out = []
    yp = fm.GOAL_INNER_HALF + fm.GOAL_POST_R
    for s in (-1, 1):
        gx = fm.FIELD_LINES[1] if s > 0 else fm.FIELD_LINES[0]
        for sy in (-1, 1):
            out += [(gx, sy * yp, fm.GOAL_POST_R), (gx + s * fm.GOAL_DEPTH, sy * yp, 0.015)]
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=os.path.join(REPO, 'config.yaml'))
    ap.add_argument('--obstacles', type=int, default=N_OBSTACLES)
    ap.add_argument('--config-only', action='store_true', help='only write generated/config_sim.yaml')
    a = ap.parse_args()
    if a.config_only:
        os.makedirs(GEN, exist_ok=True)
        make_sim_config(load_config(a.config)[0], os.path.join(GEN, 'config_sim.yaml'))
        raise SystemExit(0)
    w, u = generate(a.config, a.obstacles)
    print(f'world: {w}\nrover: {u}\nconfig: {os.path.join(GEN, "config_sim.yaml")}')
