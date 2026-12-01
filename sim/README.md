# Curling in Gazebo (Mac)

The whole stack (both marker detectors, lidar histogram, localization with the pan-tilt sweep and lock,
agent, Rerun viewer) runs **unchanged** against a Gazebo copy of the field. Only the launcher flag differs
(`tools/run_mac.sh --sim`). Gazebo runs in `sim_env`, our code in `ros_env`, both on a private domain
(`$VAR_SIM_DOMAIN`, 99, localhost only). The rover's domain is never used.

## What is simulated

| Real rover | Gazebo |
|---|---|
| field, lines, 6 marker boxes from `config.yaml` (`marker_map`) | same coordinates; tag36h11 tags, black square = `marker_size_m` |
| barriers, goals | red jersey barriers, goal posts (from `tools/field_model.py`) |
| other rovers | static rover meshes (the lidar sees their real shape), moved per test |
| LD19 lidar `/scan` (turned 90°) | 450 points, 10 Hz, ±1 cm noise, same frame `base_lidar_link` |
| gyro `/imu/data_raw` | bias + noise (the start-up calibration removes the bias) |
| `/odom` | wheel encoders of a skid-steer drive (slip when turning) |
| pan-tilt camera `/image_rect` 640x480 | `/pt/image_raw`, same width and fx ≈ 197 (≈116° wide), frame `pt_camera_link` |
| pan-tilt servo (`/ugv/pt_cmd` → `/ugv/joint_states`) | velocity motor following the command at 3 rad/s (`sim_bridge.py`) |
| OAK RGB 1280x720 | same size, fx ≈ 913, frame `oak_rgb_camera_optical_frame` |
| — | `/sim/ground_truth`: where the rover really is |

Not simulated: motion blur, light changes, Wi-Fi delays, JPEG artefacts, other rovers moving.
So the simulator is **optimistic**: the real rover will be somewhat worse.

## Run

Terminal 1:
```
sim_mode
cd ~/var_course/robot_curling
sim/gazebo.sh                                   # Gazebo window, rover at (-3.8, 0) facing +x
sim/gazebo.sh --x -4 --y 1.5 --heading 90       # another start
sim/gazebo.sh --headless                        # no window (faster), for batches
```
Terminal 2:
```
robot_mode
cd ~/var_course/robot_curling
tools/run_mac.sh --sim --goal penalty_mark      # exactly as on the rover; Enter starts the agent
```
The Rerun viewer shows the true pose as a white ghost robot and the localization error in the status.

Move the rover / place other rovers while Gazebo runs (terminal 2, stack stopped):
```
sim/place.py --robot -3.5 1.0 0                          # x y heading_deg
sim/place.py --obstacles "2.45 0.26 0; 2.45 -0.26 0"    # rovers; --obstacles "" removes them
```

### Place the rovers with the mouse
```
sim/place.py --bench                              # the 6 spare rovers in a row outside the barrier (y = -4.75)
```
In the Gazebo window: click a rover, **T** (move) → drag the red (x) / green (y) arrow; **R** (rotate) →
drag the blue ring. Or: left panel *World → Models → obstacle_N → pose*, type x / y / yaw.
Our rover too (`curling_rover`), but only while `run_mac.sh` is stopped. Other rovers may be moved any
time, also while ours drives.
```
sim/place.py --show                               # where everything is (field frame) + the typed command
sim/place.py --save my_case --goal penalty_mark   # store as a scenario: sim/run_tests.py --only my_case
```
In Rerun, the **parking map** tab (next to the legend) shows what the agent's parking logic knows.

### Every target x every layout ("dots")
```
python3 sim/make_dots.py                                                   # (re)writes sim/scenarios_dots.yaml: 30 cases
sim/run_tests.py --scenarios sim/scenarios_dots.yaml                       # all 30, scored (~45 min)
sim/run_tests.py --scenarios sim/scenarios_dots.yaml --only ring_ --viewer # one layout on all 5 targets, in Rerun
sim/run_tests.py --scenarios sim/scenarios_dots.yaml --list                # names
```
Layouts: `free_`, `on_` (rover on the target), `ring_` (3 around, open towards us), `gap_` (target in front of
the gap between 2), `angled_` (narrow V of 2 rovers at +-40 deg + 1 behind), `side_` (way in from the side).

## Many runs, scored

```
sim/run_tests.py                         # all scenarios in sim/scenarios.yaml
sim/run_tests.py --only narrow_gap       # some of them (prefix match, comma list)
sim/run_tests.py --random 20 --seed 3    # random starts, targets and blocking rovers
sim/run_tests.py --repeat 3 -- --no-pan  # options after -- go to run_mac.sh
```
Each run: teleport, start the stack, drive, stop after the agent's DONE. Scores (in `logs/sim_<time>/`):
final distance rover centre ↔ target, localization error, time, closest approach to anything
(< 0 = collision), longest standstill before DONE (rule: a stop is 10 s without movement).

## Files

| File | |
|---|---|
| `make_sim.py` | builds `generated/` (world, rover URDF, textures, `config_sim.yaml`) from `config.yaml` |
| `gazebo.launch.py`, `gazebo.sh` | Gazebo + robot_state_publisher + spawn + `sim_bridge.py` |
| `sim_bridge.py` | pan-tilt servo, `/ugv/joint_states`, `/sim/reset` (teleport) |
| `run_tests.py`, `scenarios.yaml` | batch tests |
| `place.py` | move the rover / obstacles by hand |

## What the simulator found (and what was changed on `final-run`)

| Problem (seen in Gazebo) | Change |
|---|---|
| Agent stopped 15 cm before the target on purpose (`stop_dist 0.15`); final error ≈ 11 cm | `stop_dist 0.03` (the duck is taken away) + final approach: speed ∝ distance, turn on the spot, DONE when on it or passing it (`approach_dist`, `k_approach`, `v_min`, `turn_in_place_deg`, `pass_radius`) |
| **Other rovers are almost invisible to the lidar**: the beam (~15 cm high) passes over their chassis and hits only their lidar/camera mast. Confirmed in `lab1/bags/mcap/run07_2robots_gap`: rovers appear as 1–11 cm fragments. Gaps look far wider than they are; the robot clips the hidden body | `detection_node.obstacle_inflation: 0.12`: every reading becomes a 12 cm disc |
| Gap between two objects measured between bin centres (up to ~9 cm too wide) and compared with the bare robot width | measured from the bin edges facing the gap; merged unless > robot width + `gap_margin` (0.10) |
| Front check only within ±30°: an obstacle 35–60° off the nose but in the robot's path was missed | the corridor test uses the whole ±60° histogram |
| SIDESTEP could last forever (drove 3.5 m past the target) | back to CRUISE after `avoid_max_m` |
| — | last-resort brake (`robot_half_*`, `brake_margin`, `brake_time`) and anti-stall (`stall_s`): never 10 s still |
| No marker pair in view at the start (facing away / a wall): drove blind along the start heading | turn on the spot in 60° steps with short pauses until anchored (`search_*`) |
| Pan-tilt locked on the marker straight ahead, which the fixed OAK already sees: one bearing instead of two | the lock prefers markers the OAK does NOT see (second bearing); re-aims when it only duplicates the OAK; a marker it cannot detect is skipped for `aim_skip_s` |
| Start on the penalty mark: only marker 5 usable, the sweep repeated forever (needs a pair) | single-marker anchor: distance + bearing + the direction the tag faces (new `Detection.yaw`, from the AprilTag pose) gives the heading (`single_*`) |
| No fix after a full turn on the spot | explore: drive `explore_m` towards open space (avoidance on), look around again, repeat |
| Rover ON the target / around it | park at the closest free spot (`park_*`); `goal_ignore_radius 0` (the 4 cm duck is below the lidar; a rover on the target must not be ignored) |

Results on the Mac (Gazebo, `run_tests.py`):

| | runs | reached | collisions | free target: final distance | occupied target | longest standstill |
|---|---|---|---|---|---|---|
| before (`final-run` as committed) | 12 | 12* | 4 | ≈ 11 cm mean (stops 15 cm before) | — | 2 runs drove blind ~70 s (no fix) |
| after, fixed scenarios | 18 | 18 | 0 | 3.2 cm mean, 2.3 cm median | parks 40–47 cm away, 9–17 cm from the other rovers | < 4 s |
| after, 20 random scenarios | 20 | 20 | 0 | 2.3 cm mean, 1.6 cm median | 39–43 cm | < 10 s |

\* stopped near the target; the agent's DONE was not logged then.
