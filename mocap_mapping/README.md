# Human-arm motion mapping to the Franka Research 3

This folder turns recorded human arm motion into motion targets for the FR3. It is phase 2 of the project plan and the input to the OSC impedance controller.

**Author:** Rohan Kumar Yadav

## Contents

1. [What it does](#1-what-it-does)
2. [Current results](#2-current-results)
3. [Setup](#3-setup)
4. [Get the data](#4-get-the-data)
5. [Quick start: one recording](#5-quick-start-one-recording)
6. [Full pipeline](#6-full-pipeline)
7. [Using the targets in the controller](#7-using-the-targets-in-the-controller)
8. [Method](#8-method)
9. [Files](#9-files)
10. [Limitations and open work](#10-limitations-and-open-work)
11. [Troubleshooting](#11-troubleshooting)

## 1. What it does

```
Cornell mocap CSV (120 Hz)
  -> load shoulder, elbow, wrist, hand rotation   (cornell.py)
  -> filter, reject spikes, handle dropouts       (map_arm.py)
  -> swivel angle + singularity gating
  -> clutch mapping to the robot base frame
  -> critically damped reference model
  -> <file>_reach_targets.csv                     (read by the controller)
  -> feasibility check with inverse kinematics    (ik_check.py)
```

## 2. Current results

Data: Cornell bimanual handovers, 12 pairs, 24 people, 360 recordings. Giver's right arm, reach phase.

| Data quality | Recordings |
|---|---|
| OK (used) | 337 |
| WARN (gap longer than 0.1 s) | 11 |
| EXCLUDE (no usable reach data) | 12 |

Feasibility over the 337 OK reaches, from home pose `A_low` (TCP at (0.375, 0, 0.20) m, λ = 1):

| IK setting | Successful reaches |
|---|---|
| TCP pose only | 315 / 337 (93.5%) |
| TCP pose + swivel, swivel limited to 45°/s, speed-aware 0.8 | 332 / 337 (98.5%) |

The remaining failures in both rows are joint speed. With swivel on, the robot elbow lags the human by 0° at the median and 32° at the 95th percentile.

A reach succeeds if position error < 5 mm, orientation error < 2°, no joint limit is hit, and joint speed (averaged over 50 ms) stays below the FR3 limit. **The settings were tuned on the same data they are scored on.**

The CSV files behind these numbers are in [`results/`](results/).

## 3. Setup

```bash
conda create -n fr3 python=3.10
conda activate fr3
conda install -c conda-forge pinocchio
pip install numpy pandas matplotlib remotezip
```

### Robot model

The scripts need `fr3_hand.urdf` (FR3 with the Franka Hand) in this folder. It must contain the frame `fr3_hand_tcp` and the joints `fr3_joint1` to `fr3_joint7`.

If the file is not in the repository, generate it from [franka_description](https://github.com/frankarobotics/franka_description) (needs Docker and a bash shell):

```bash
git clone https://github.com/frankarobotics/franka_description
cd franka_description
./scripts/create_urdf.sh fr3
# copy urdfs/fr3_franka_hand.urdf to mocap_mapping/fr3_hand.urdf
```

Only the kinematics are used here, so the mesh files are not needed.

## 4. Get the data

Dataset: [Cornell bimanual handovers, Zenodo 7767535](https://zenodo.org/records/7767535). The full zip is about 9 GB. The script downloads only the OptiTrack global-frame CSVs.

Run all commands from inside `mocap_mapping/`.

```bash
python get_cornell.py list                  # show what is in the dataset
python get_cornell.py get --pair P07_P08    # one pair, for a first test
python get_cornell.py get --all             # all pairs
```

If partial download fails, download the zip by hand and run:

```bash
python get_cornell.py get --zip "path/to/Bimanual Handovers Dataset.zip" --all
```

Expected layout:

```
mocap_mapping/data/Bimanual Handovers Dataset/P07_P08/OptiTrack_Global_Frame/P07_P08_double_bag.csv
```

In a file name `Pab_Pcd_...`, the first ID is the giver. Do not commit `data/`.

## 5. Quick start: one recording

Put the file path in quotes because it contains spaces.

```bash
python cornell.py  "data/Bimanual Handovers Dataset/P07_P08/OptiTrack_Global_Frame/P07_P08_double_bag.csv"
python plot_arm.py "data/Bimanual Handovers Dataset/P07_P08/OptiTrack_Global_Frame/P07_P08_double_bag.csv"
python map_arm.py  "data/Bimanual Handovers Dataset/P07_P08/OptiTrack_Global_Frame/P07_P08_double_bag.csv"
```

| Command | Check | Output |
|---|---|---|
| `cornell.py` | Sample rate is 120 Hz, valid frames near 100%, plausible arm lengths | Printed summary |
| `plot_arm.py` | Arm motion and swivel angle look sensible | `..._reach_arm.png` |
| `map_arm.py` | No large jumps, targets within reach | `..._reach_map.png`, `..._reach_targets.csv` |

`map_arm.py` options:

| Option | Default | Meaning |
|---|---|---|
| `--urdf` | `fr3_hand.urdf` | Robot model |
| `--phase` | `reach` | `reach`, `transfer`, `retreat` or `all` |
| `--lam` | 1.0 | Position scale λ |
| `--kappa` | 1.0 | Swivel scale κ |
| `--absolute` | off | Map wrist position instead of wrist relative to shoulder |
| `--role` | `giver` | `giver` or `receiver` |
| `--side` | `R` | `R` or `L` arm |

## 6. Full pipeline

First download all pairs, then run in this order. Each step uses files written by the earlier ones, in `results_all/`.

```bash
# 1. Mark every recording OK / WARN / EXCLUDE
python data_quality.py

# 2. Map all recordings, per-person statistics, 95% confidence intervals
python analyze_all.py
python analyze_all.py --clean

# 3. Study of motion scale and home position (simple workspace model)
python home_scale_study.py

# 4. IK check: TCP pose only
python ik_check.py --candidates A_low --no-swivel --filtered-speed

# 5. IK check: with swivel (the 98.5% result)
python ik_check.py --candidates A_low --swivel-rate 45 --speed-aware 0.8 --filtered-speed
```

To compare home poses, use `--candidates current,A,A_low,B`. For a quick test, add `--limit 10`.

| Step | Main outputs in `results_all/` |
|---|---|
| 1 | `data_quality.csv` |
| 2 | `all_recordings.csv`, `per_person*.csv`, `estimates*.csv`, plots |
| 3 | `home_scale_grid.csv`, `home_scale.png` |
| 4 | `ik_check_noswivel_fs.csv` and `.png` |
| 5 | `ik_check_sw45_sa0.8_fs.csv` and `.png` |

> **Cached results:** after changing the mapping code or the URDF, add `--force` to `analyze_all.py`, `home_scale_study.py` and `ik_check.py`. Otherwise they reuse old results.

## 7. Using the targets in the controller

`<file>_reach_targets.csv` has one row per frame. All poses are in the robot base frame, for the `fr3_hand_tcp` frame. Units are m, s and rad. Quaternions are x, y, z, w.

| Columns | Meaning |
|---|---|
| `t`, `phase` | Time from start of segment, phase label |
| `pd_x/y/z`, `Rd_q*` | Desired TCP pose before the reference model |
| `pm_x/y/z`, `Rm_q*` | **Smoothed TCP pose. Use this as the controller target.** |
| `vm_*`, `am_*` | Reference linear velocity and acceleration |
| `wm_*` | Reference angular velocity (base frame) |
| `psi_d` | Robot swivel target, unsmoothed |
| `psi_s` | **Smoothed swivel target** |
| `psi_h`, `w` | Human swivel angle, gating weight (0 = ignore swivel, 1 = follow) |
| `tracking_ok`, `reclutch` | 0 while tracking is lost (target held); 1 on the frame where tracking resumes |
| `rot_deg` | Hand rotation from the start pose |

### Important: home pose

`map_arm.py` builds targets around `Q_HOME` = [0, -0.3, 0, -2.2, 0, 2.0, π/4] (TCP near (0.484, 0, 0.413) m). The results in section 2 use the home pose `A_low`. **The CSV is not shifted to `A_low` automatically.**

To use `A_low`:

1. Start the robot at the `A_low` joint angles. `ik_check.py` prints them under "Home configurations". With the URDF above they are about [113, 56, -107, -157, 66, 119, 0]°.
2. Shift the position: `p_target = pm - pd[first row] + [0.375, 0, 0.20]`.
3. Keep the orientation `Rm` as it is.
4. Shift the swivel: `psi_target = psi_A_low + (psi_s - psi_d[first row])`, where `psi_A_low` is the robot swivel angle at the `A_low` joint angles. Wrap angle differences to [-π, π].

### Limits the controller must still apply

The 45°/s swivel rate limit and the speed-aware swivel exist **only in `ik_check.py`**. They are not applied to the exported CSV. The controller or the CBF-QP filter has to enforce joint speed, joint limits and the swivel rate.

## 8. Method

**Arm points.** Shoulder, elbow and wrist are the upper-arm, forearm and hand bone origins. The data is rotated to a z-up frame, then yawed so the person faces the robot's +x axis.

**Position mapping (clutch).** With `x = wrist - shoulder` and `x0` its value at engagement:

```
p_d = p0 + λ · Ry · (x - x0)
```

Using the shoulder-relative position removes torso sway. In the statistics, 26% of reaches leave the simple workspace model from the `Q_HOME` pose, against 50% with absolute wrist position.

**Orientation mapping.** The hand's rotation since engagement is applied to the robot's home orientation.

**Swivel angle.** The angle of the elbow around the shoulder-to-wrist line, measured from vertical. Its change since engagement, scaled by κ, is added to the robot's home swivel.

**Singularity gating.** The swivel is ill-defined when the arm is nearly straight or the wrist is nearly above or below the shoulder. The weight `w` fades from 1 to 0 as the elbow's distance from the shoulder-wrist line drops from 6 to 3 cm, or the wrist's horizontal distance from the shoulder drops from 10 to 5 cm.

**Glitch handling.**

| Problem | Handling |
|---|---|
| Position spike (faster than 5 m/s) | Sample treated as missing |
| Short dropout | Extrapolate for up to 0.1 s |
| Tracking lost for more than 0.1 s | Hold the target, then re-clutch without a jump |
| Hand orientation flip (faster than 2400°/s) | Hold; if it lasts more than 0.1 s, re-anchor |

**Filtering.** Alpha-beta filter on positions (α = 0.5, β = 0.1), low-pass on hand rotation (α = 0.3), then a critically damped second-order reference model (ω = 8 rad/s).

## 9. Files

| File | Purpose |
|---|---|
| `get_cornell.py` | Download the mocap CSVs |
| `cornell.py` | Load one recording |
| `plot_arm.py` | Plot the human arm motion |
| `map_arm.py` | Map one recording to FR3 targets |
| `batch_map.py` | Map one folder, both modes, with summary |
| `data_quality.py` | Classify all recordings |
| `analyze_all.py` | Statistics over all people |
| `home_scale_study.py` | Choose λ and home position |
| `ik_check.py` | Inverse-kinematics feasibility check |
| `gap_report.py` | Debug dropouts in one recording (run `map_arm.py` on it first) |
| `rot_spikes.py` | Debug fast hand rotations (run `data_quality.py` first) |
| `results/` | Saved result tables |

`batch_map.py` usage:

```bash
python batch_map.py "data/Bimanual Handovers Dataset/P07_P08/OptiTrack_Global_Frame"
```

## 10. Limitations and open work

- Kinematic check only. No dynamics, torque limits, self-collision or obstacle checks, and no hardware tests.
- Settings were tuned on the Cornell data, with no held-out test set.
- Only the giver's right arm in the reach phase has been evaluated.
- The home-position study uses an approximate spherical workspace.
- Still to do: CMU stretched and raised-arm stress cases, a minimum-jerk reference, and automated tests.

## 11. Troubleshooting

| Error or symptom | Fix |
|---|---|
| `No module named pinocchio` | Run `conda activate fr3` |
| Cannot open `fr3_hand.urdf` | Put it in this folder or pass `--urdf path` |
| `no recordings under ...` | Run from `mocap_mapping/` and check the layout in section 4 |
| `unexpected file name` | Keep the original dataset file names |
| `data_quality.csv not found` | Run `python data_quality.py` first |
| Numbers do not change after an edit | Add `--force` |
