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
- **Rohan Kumar Yadav**: supervised student

## Status

Early stage, work in progress. Simulation only; no hardware has been used.
