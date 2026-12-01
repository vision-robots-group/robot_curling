"""Lidar histogram (/obj_detect) for the live Rerun viewer: what the agent sees and WHY.

Runs the team's own DetectionNode.make_histogram and fill_small_gaps (object_detection_pkg) on
each /scan, so the viewer knows which bins were MERGED (gap filled) and every gap between two
near objects, measured twice:
  bins   = what fill_small_gaps checks: distance between the edges of the two edge bins that face
           the gap (never wider than the real gap)
  points = the real gap in the lidar points: closest pair of points of the two objects
A gap is merged when bins <= robot_width + gap_margin (0.265 + 0.10 m). An OPEN gap whose points gap
is narrower than the robot + a margin is the dangerous case: the agent may try to drive through.
Pure numpy + the team module; no ROS, no Rerun here.
"""
import math
from types import SimpleNamespace

import numpy as np

try:
    from object_detection_pkg.detection_node import DetectionNode
except ImportError:          # workspace not sourced: the viewer just skips the histogram
    DetectionNode = None

ROBOT_WIDTH = 0.255 + 0.01          # = DetectionNode.robot_width
PASS_MARGIN = 0.10                  # a gap must be this much wider than the robot to be really passable
LIDAR_OFFSET = math.pi / 2          # LidarSubscriber: lidar angle + 90 deg = robot angle


def team(params):
    """A stand-in 'self' for the team's DetectionNode methods (same fields)."""
    safe = float(params.get('safe_distance', 1.0))
    shim = SimpleNamespace(
        fov=math.radians(float(params.get('hist_fov_deg', 120.0)) / 2),
        bin_width=math.radians(float(params.get('bin_width_deg', 5.0))),
        is_depth=False, safe_distance=safe,
        danger_zone=safe * float(params.get('danger_zone_factor', 1.2)), robot_width=ROBOT_WIDTH,
        gap_margin=float(params.get('gap_margin', 0.10)),
        obstacle_inflation=float(params.get('obstacle_inflation', 0.0)))
    shim.inflate_reading = lambda v, c, d, a, r: DetectionNode.inflate_reading(shim, v, c, d, a, r)
    shim.point = lambda d, a: DetectionNode.point(shim, d, a)
    return shim


def scan_to_robot(ranges, angle_min, angle_inc, range_min, range_max):
    """LidarSubscriber._valid: (distances, angles) in the robot frame (angle 0 = forward)."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + np.arange(len(r)) * angle_inc + LIDAR_OFFSET
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    return r[ok], np.arctan2(np.sin(a[ok]), np.cos(a[ok]))


def analyse(shim, dist, ang):
    """Raw and gap-filled histogram of one scan + the gaps between near objects."""
    raw = DetectionNode.make_histogram(shim, list(dist), list(ang))
    filled = DetectionNode.fill_small_gaps(shim, list(raw))
    merged = [math.isfinite(f) and not (math.isfinite(r0) and abs(f - r0) < 1e-6)
              for (r0, _), (f, _) in zip(raw, filled)]
    # objects = runs of consecutive bins closer than the danger zone (as fill_small_gaps)
    objects = []
    for i, (d, _) in enumerate(raw):
        if math.isfinite(d) and d < shim.danger_zone:
            if objects and objects[-1][-1] == i - 1:
                objects[-1].append(i)
            else:
                objects.append([i])
    half = shim.bin_width / 2
    pts = np.stack([dist * np.cos(ang), dist * np.sin(ang)], axis=1) if len(dist) else np.zeros((0, 2))

    def object_points(bins):
        lo, hi = raw[bins[0]][1] - half, raw[bins[-1]][1] + half
        sel = (ang >= lo) & (ang <= hi) & (dist < shim.danger_zone)
        return pts[sel]

    gaps = []
    for left, right in zip(objects, objects[1:]):
        (dl, al), (dr, ar) = raw[left[-1]], raw[right[0]]
        al, ar = al + half, ar - half           # the bin edges facing the gap (as fill_small_gaps)
        pl = np.array([dl * math.cos(al), dl * math.sin(al)])
        pr = np.array([dr * math.cos(ar), dr * math.sin(ar)])
        bins_gap = float(np.hypot(*(pr - pl)))
        a_pts, b_pts = object_points(left), object_points(right)
        if len(a_pts) and len(b_pts):
            dd = np.linalg.norm(a_pts[:, None, :] - b_pts[None, :, :], axis=2)
            k = np.unravel_index(np.argmin(dd), dd.shape)
            points_gap, ends = float(dd[k]), (a_pts[k[0]], b_pts[k[1]])
        else:
            points_gap, ends = bins_gap, (pl, pr)
        if bins_gap <= shim.robot_width + shim.gap_margin:
            verdict = 'merged'
        elif points_gap < ROBOT_WIDTH + PASS_MARGIN:
            verdict = 'too narrow'      # open for the agent, but the robot does not really fit
        else:
            verdict = 'open'
        gaps.append(dict(bins=bins_gap, points=points_gap, ends=ends, verdict=verdict))
    return raw, filled, merged, gaps


def wedge(r, a, bw, steps=4):
    """Polygon (x, y) of a histogram bin from the robot centre out to r."""
    edge = [(r * math.cos(t), r * math.sin(t)) for t in np.linspace(a - bw / 2, a + bw / 2, steps)]
    return [(0.0, 0.0)] + edge


def bins_mesh(hist, merged, bw, safe, danger, max_range=3.0, z=0.004):
    """Mesh3D arrays for the bins: red < safe, orange < danger zone, pale beyond; magenta = merged;
    grey stub = unknown (NaN: no reading, the agent counts it as blocked at near_dist)."""
    verts, cols, tris = [], [], []
    for (d, a), m in zip(hist, merged):
        known = math.isfinite(d)
        r = min(d, max_range) if known else 0.25
        if not known:
            col = (150, 150, 150, 90)
        elif m:
            col = (230, 40, 230, 170)
        elif d < safe:
            col = (230, 40, 40, 150)
        elif d < danger:
            col = (250, 150, 20, 130)
        else:
            col = (90, 200, 90, 45)
        p = wedge(r, a, bw * 0.94)
        base = len(verts)
        verts += [(x, y, z) for x, y in p]
        cols += [col] * len(p)
        tris += [(base, base + k, base + k + 1) for k in range(1, len(p) - 1)]
    return verts, cols, tris


def outline(hist, max_range=3.0, z=0.006):
    strips, cur = [], []
    for d, a in hist:
        if not math.isfinite(d):
            if len(cur) > 1:
                strips.append(cur)
            cur = []
            continue
        r = min(d, max_range)
        cur.append((r * math.cos(a), r * math.sin(a), z))
    if len(cur) > 1:
        strips.append(cur)
    return strips


GAP_COLOUR = {'merged': (230, 40, 230), 'too narrow': (255, 40, 40), 'open': (60, 220, 60)}


def agent_guides(agent):
    """The agent's decision zones (robot frame): front corridor, front cone, side sectors."""
    safe = float(agent.get('safe_distance', 0.5))
    hw = float(agent.get('half_width', 0.2))
    fov = math.radians(float(agent.get('fov_deg', 30.0)))
    s0 = math.radians(float(agent.get('side_start_deg', 10.0)))
    s1 = math.radians(float(agent.get('side_limit_deg', 45.0)))
    near = float(agent.get('near_dist', 1.5))
    z = 0.008
    corridor = [[(0, -hw, z), (safe, -hw, z), (safe, hw, z), (0, hw, z), (0, -hw, z)]]
    cone = [[(0, 0, z), (near * math.cos(s * fov), near * math.sin(s * fov), z)] for s in (1, -1)]
    sides = [[(safe * math.cos(t), s * safe * math.sin(t), z) for t in np.linspace(s0, s1, 12)]
             for s in (1, -1)]
    return corridor, cone, sides
