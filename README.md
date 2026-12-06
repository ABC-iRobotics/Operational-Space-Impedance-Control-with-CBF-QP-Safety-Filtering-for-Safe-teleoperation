# Human-arm teleoperation of a 7-DOF arm: OSC impedance control with CBF-QP safety filter

A simulation framework in which the arm of a human operator, tracked by a
motion-capture system or estimated as a skeleton from a depth camera,
teleoperates a torque-controlled 7-DOF robot arm (Franka Research 3).

- The operator's hand defines the target pose of the robot's tool centre point.
- The operator's elbow (swivel angle) defines how the redundant seventh joint
  is used, so the motion looks human-like.
- An operational-space (OSC) impedance controller computes the joint torques.
- A control-barrier-function QP (CBF-QP) safety filter keeps the arm out of
  forbidden zones and within joint and torque limits.
- The first stage is simulation only, in NVIDIA Isaac Sim, with Pinocchio for
  the kinematics and dynamics. Online payload estimation is planned as a bridge
  to online dynamic identification.

The work follows a six-step development plan (3 weeks per step, 18 weeks in
total), each step with internal checks and an exit gate. See `docs/`.

## People

- **Ármin Károly**: supervisor, project lead
- **Rohan Kumar Yadav**: supervised student. Works on the human-motion input (plan phase 2): maps recorded human arm motion (Cornell bimanual handovers dataset, 24 people) to Franka Research 3 targets. Code and results are in [`mocap_mapping/`](mocap_mapping/README.md).
  - Data loading, quality checks (337 of 360 recordings usable), filtering, swivel angle with singularity gating, clutch mapping and reference model.
  - Handling of mocap glitches: hand-orientation flips, position spikes and dropouts (the target holds, then re-clutches when the arm returns).
  - Kinematic feasibility check on the FR3 model with Pinocchio: 98.5% of 337 reaches stay within joint limits and speeds. The elbow lags the human by 0° at the median and 32° at the 95th percentile. Settings were tuned on the same data.
  - Still open: CMU stretched/raised-arm stress cases, minimum-jerk reference, tests.

## Status

Early stage, work in progress. Simulation only; no hardware has been used.