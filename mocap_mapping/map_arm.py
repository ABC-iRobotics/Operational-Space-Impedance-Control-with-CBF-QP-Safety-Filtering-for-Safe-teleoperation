"""Step 7: map a recorded human arm movement onto FR3 targets (method Sections 3, 4, 6).

usage:  python map_arm.py <file.csv> [--urdf fr3_hand.urdf] [--phase reach] [--lam 1.0]
                          [--kappa 1.0] [--absolute] [--role giver] [--side R]

Per frame:  filter arm -> swivel psi_h + gating w -> clutch mapping (eq. 3) -> reference model.
Writes <file>_<phase>_targets.csv (what the OSC reads each step) and <file>_<phase>_map.png.
Needs cornell.py in the same folder and Pinocchio (conda env fr3).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pinocchio as pin

import cornell

Z = np.array([0.0, 0.0, 1.0])
Q_HOME = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, np.pi / 4])   # bent elbow, hand in front


# ---------------- geometry ----------------
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def swivel(pS, pE, pW):
    """eq. (2); also |u_perp| and rho for the gating of eq. (7)."""
    sw = pW - pS
    a = sw / np.linalg.norm(sw)
    se = pE - pS
    u = se - (se @ a) * a
    v = Z - (Z @ a) * a
    v = v / np.linalg.norm(v)
    return np.arctan2(v @ np.cross(a, u), v @ u), np.linalg.norm(u), np.linalg.norm(sw[:2])


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def gate(u, rho, u0=0.03, u1=0.06, r0=0.05, r1=0.10):
    return smoothstep((u - u0) / (u1 - u0)) * smoothstep((rho - r0) / (r1 - r0))


# ---------------- filters (Section 3) ----------------
class AlphaBeta:
    """alpha-beta filter on R^3 with a spike gate: a sample further from the prediction than a human
    point can move (max_speed, m/s) is treated as missing. A lasting change is accepted after a few
    frames because the allowance grows with the time since the last accepted sample."""

    def __init__(self, alpha=0.5, beta=0.1, max_extrap=0.1, max_speed=5.0):
        self.a, self.b, self.max_extrap, self.max_speed = alpha, beta, max_extrap, max_speed
        self.x = self.v = None
        self.since = 0.0
        self.rejected = 0

    def step(self, z, dt):
        missing = z is None or np.isnan(z).any()
        if self.x is None:
            if missing:
                return None
            self.x, self.v = np.array(z, float), np.zeros(3)
            return self.x.copy()
        xp = self.x + (self.v * dt if self.since < self.max_extrap else 0)
        if not missing and np.linalg.norm(z - xp) > self.max_speed * (self.since + dt):
            missing = True                # spike: treat as missing
            self.rejected += 1
        if missing:                       # dropout: extrapolate briefly, then hold
            self.since += dt
            self.x = xp
            if self.since >= self.max_extrap:
                self.v[:] = 0
            return self.x.copy()
        self.since = 0.0
        r = z - xp
        self.x = xp + self.a * r
        self.v = self.v + self.b / dt * r
        return self.x.copy()


class RotFilter:
    """Manifold low-pass filter with a spike gate for mocap hand-orientation flips.
    A raw sample that turns away from the last accepted one faster than max_rate is rejected
    (the last value is held). Rejected frames do not widen the allowance, only missing frames do.
    If the change is still there after `resync` seconds it is a lasting flip: the orientation is
    re-anchored (output stays continuous, later motion is followed relative to the new value)."""

    def __init__(self, alpha=0.3, max_rate=np.radians(2400), resync=0.1):
        self.a, self.R = alpha, None
        self.max_rate, self.resync = max_rate, resync
        self.last = self.last_c = None        # last accepted raw sample, and its corrected value
        self.C = np.eye(3)                    # body-frame correction: corrected = raw @ C
        self.since = self.gap = 0.0           # time since last accepted / of it, missing samples
        self.rejected = self.reanchored = 0

    def step(self, Rraw, dt=1 / 120):
        valid = Rraw is not None and not np.isnan(Rraw).any()
        if self.last is not None:
            self.since += dt
            if not valid:
                self.gap += dt
        if not valid:
            return None if self.R is None else self.R.copy()
        if self.last is not None:
            ang = np.linalg.norm(pin.log3(Rraw @ self.last.T))
            if ang > self.max_rate * (self.gap + dt):
                if self.since < self.resync:                   # spike: hold
                    self.rejected += 1
                    return self.R.copy()
                self.C = Rraw.T @ self.last_c                  # lasting flip: re-anchor (hand bone frame relabelled)
                self.reanchored += 1
        self.last, self.since, self.gap = Rraw.copy(), 0.0, 0.0
        Rc = Rraw @ self.C
        self.last_c = Rc.copy()
        if self.R is None:
            self.R = Rc.copy()
        else:
            self.R = pin.exp3(self.a * pin.log3(Rc @ self.R.T)) @ self.R
            U, _, Vt = np.linalg.svd(self.R)
            self.R = U @ Vt
        return self.R.copy()


# ---------------- reference model (Section 4) ----------------
class ReferenceModel:
    """Critically damped 2nd-order filter on position and rotation."""

    def __init__(self, p, R, wp=8.0, wr=8.0):
        self.p, self.v, self.R, self.w = p.copy(), np.zeros(3), R.copy(), np.zeros(3)
        self.wp, self.wr = wp, wr

    def step(self, p_d, Rd, dt):
        a = self.wp ** 2 * (p_d - self.p) - 2 * self.wp * self.v
        al = self.wr ** 2 * pin.log3(Rd @ self.R.T) - 2 * self.wr * self.w
        self.v = self.v + a * dt
        self.p = self.p + self.v * dt
        self.w = self.w + al * dt
        self.R = pin.exp3(self.w * dt) @ self.R
        return self.p.copy(), self.v.copy(), a, self.R.copy(), self.w.copy(), al


# ---------------- robot (Pinocchio, fingers locked) ----------------
class FR3:
    def __init__(self, urdf):
        full = pin.buildModelFromUrdf(urdf)
        lock = [full.getJointId(n) for n in full.names if "finger" in n]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full)) if lock else full
        self.data = self.model.createData()
        self.tcp = self.model.getFrameId("fr3_hand_tcp")
        self.j = [self.model.getJointId(f"fr3_joint{k}") for k in (2, 4, 6)]

    def fk(self, q):
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T = self.data.oMf[self.tcp]
        pS, pE, pW = (self.data.oMi[j].translation.copy() for j in self.j)
        return T.translation.copy(), T.rotation.copy(), pS, pE, pW


def yaw_calibration(pRS, pLS):
    """R_y: turns the person's facing direction onto robot +x."""
    left = np.nanmedian(pLS - pRS, axis=0)
    fwd = np.cross(left, Z)
    yaw = np.arctan2(fwd[1], fwd[0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ---------------- main loop ----------------
def run(file, urdf, phase="reach", lam=1.0, kappa=1.0, absolute=False, role="giver", side="R", max_gap=0.1):
    rec = cornell.load(file, role, side)
    sl = slice(None) if phase == "all" else cornell.segment(rec, phase)
    idx = range(*sl.indices(len(rec.t)))
    robot = FR3(urdf)
    p0, R0, rS, rE, rW = robot.fk(Q_HOME)
    psi0, ur, rr = swivel(rS, rE, rW)
    w_robot = gate(ur, rr)
    Ry = yaw_calibration(rec.pRS[sl], rec.pLS[sl])

    fS, fE, fW, fR = AlphaBeta(), AlphaBeta(), AlphaBeta(), RotFilter()
    ref = ReferenceModel(p0, R0)
    engaged, psi_prev, dpsi = False, None, 0.0
    t_valid, n_reclutch, p_d_last, Rd_last = None, 0, None, None   # dropout re-clutch state
    sp, sv = 0.0, 0.0                                              # smoothed swivel increment (omega 8)
    rows = []
    psi_h_last, rot_last, psid_last, n_lost = 0.0, 0.0, psi0, 0
    pos_rej = rot_rej = rot_re = 0

    def emit(k, dt, p_d, Rd, psid, psi_s, psi_h, w, rot_deg, ok, rc):
        pm, vm, am, Rm, wm, alm = ref.step(p_d, Rd, dt)
        qd, qm = pin.Quaternion(Rd).coeffs(), pin.Quaternion(Rm).coeffs()  # x y z w
        rows.append(dict(t=rec.t[k] - rec.t[idx[0]], phase=rec.phase[k],
                         pd_x=p_d[0], pd_y=p_d[1], pd_z=p_d[2],
                         Rd_qx=qd[0], Rd_qy=qd[1], Rd_qz=qd[2], Rd_qw=qd[3], psi_d=psid, psi_s=psi_s,
                         tracking_ok=int(ok), reclutch=int(rc),
                         pm_x=pm[0], pm_y=pm[1], pm_z=pm[2],
                         Rm_qx=qm[0], Rm_qy=qm[1], Rm_qz=qm[2], Rm_qw=qm[3],
                         vm_x=vm[0], vm_y=vm[1], vm_z=vm[2], am_x=am[0], am_y=am[1], am_z=am[2],
                         wm_x=wm[0], wm_y=wm[1], wm_z=wm[2],
                         psi_h=psi_h, w=w, rot_deg=rot_deg))

    for i, k in enumerate(idx):
        dt = rec.t[k] - rec.t[k - 1] if i else 1 / 120
        raw_ok = not any(np.isnan(v).any() for v in (rec.pS[k], rec.pE[k], rec.pW[k], rec.Rh[k]))
        reclutch = False
        lost = engaged and not raw_ok and t_valid is not None and rec.t[k] - t_valid > max_gap
        if raw_ok:
            reclutch = engaged and t_valid is not None and rec.t[k] - t_valid > max_gap
            t_valid = rec.t[k]
        if lost:                                     # tracking lost for > max_gap: freeze the target (hold pose)
            n_lost += 1
            sv += (64.0 * (kappa * dpsi - sp) - 16.0 * sv) * dt
            sp += sv * dt
            emit(k, dt, p_d_last, Rd_last, psid_last, wrap(psi0 + sp), psi_h_last, 0.0, rot_last, False, False)
            continue
        if reclutch:                                 # arm was lost for > max_gap: restart the filters on the new data
            pos_rej += fS.rejected + fE.rejected + fW.rejected
            rot_rej, rot_re = rot_rej + fR.rejected, rot_re + fR.reanchored
            fS, fE, fW, fR = AlphaBeta(), AlphaBeta(), AlphaBeta(), RotFilter()
        S, E, W = fS.step(rec.pS[k], dt), fE.step(rec.pE[k], dt), fW.step(rec.pW[k], dt)
        Rh = fR.step(rec.Rh[k], dt)
        if S is None or E is None or W is None or Rh is None:
            continue
        psi_h, u, rho = swivel(S, E, W)
        w = min(gate(u, rho), w_robot)
        x = W if absolute else W - S                 # shoulder-relative removes torso sway
        if reclutch and p_d_last is not None:        # re-clutch: shift the human reference so the target does not jump
            x0 = x - Ry.T @ (p_d_last - p0) / max(lam, 1e-9)
            Rh0 = Ry.T @ R0 @ Rd_last.T @ Ry @ Rh
            psi_prev = psi_h
            n_reclutch += 1
        if not engaged:                              # clutch: store human + robot reference
            x0, Rh0, psi_prev, engaged = x.copy(), Rh.copy(), psi_h, True
        if raw_ok:                                   # the swivel needs real S, E, W: no integration over extrapolated points
            d = wrap(psi_h - psi_prev)               # wrapped increment
            psi_prev = psi_h
            if w > 0:                                # frozen while gated
                dpsi += d
        p_d = p0 + lam * Ry @ (x - x0)                                  # eq. (3)
        Rd = Ry @ (Rh @ Rh0.T) @ Ry.T @ R0
        psid = wrap(psi0 + kappa * dpsi)
        p_d_last, Rd_last, psid_last, psi_h_last = p_d, Rd, psid, psi_h
        sv += (64.0 * (kappa * dpsi - sp) - 16.0 * sv) * dt            # critically damped, omega 8
        sp += sv * dt
        rot_last = float(np.degrees(np.linalg.norm(pin.log3(Rh @ Rh0.T))))
        emit(k, dt, p_d, Rd, psid, wrap(psi0 + sp), psi_h, w, rot_last, True, reclutch)
    df = pd.DataFrame(rows)
    return df, dict(p0=p0, psi0=psi0, w_robot=w_robot, Ry=Ry, rec=rec, rot_rejected=rot_rej + fR.rejected, rot_reanchored=rot_re + fR.reanchored,
                    n_reclutch=n_reclutch, n_lost=n_lost, pos_rejected=pos_rej + fS.rejected + fE.rejected + fW.rejected)


def report_and_plot(df, info, file, phase):
    p0 = info["p0"]
    P = df[["pd_x", "pd_y", "pd_z"]].to_numpy()
    disp = np.linalg.norm(P - p0, axis=1)
    reach = np.linalg.norm(P - [0, 0, 0.333], axis=1)
    spd = np.linalg.norm(df[["vm_x", "vm_y", "vm_z"]].to_numpy(), axis=1)
    print(f"frames mapped        : {len(df)} ({df.t.iloc[-1]:.2f} s)")
    print(f"robot home TCP       : {np.round(p0, 3)} m,  robot ψ0 {np.degrees(info['psi0']):.1f}°,"
          f"  robot gating {info['w_robot']:.2f}")
    print(f"TCP target moves     : {disp.max():.3f} m from home (end {np.round(P[-1], 3)})")
    print(f"hand rotation        : up to {df.rot_deg.max():.1f}°  ({info['rot_rejected']} samples rejected, {info['rot_reanchored']} re-anchored)")
    print(f"dropout re-clutches  : {info['n_reclutch']},  frames frozen (tracking lost > 0.1 s): {info['n_lost']},"
          f"  position spikes rejected: {info['pos_rejected']}")
    print(f"max dist from robot shoulder: {reach.max():.3f} m  (FR3 limit about 0.855 m for the TCP)")
    print(f"max reference speed  : {spd.max():.2f} m/s")
    print(f"robot swivel ψ_d     : {np.degrees(df.psi_d.iloc[0]):.1f}° -> {np.degrees(df.psi_d.iloc[-1]):.1f}°")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    t = df.t
    for a, c in zip("xyz", ["#1f77b4", "#ff7f0e", "#2ca02c"]):
        ax[0].plot(t, df[f"pd_{a}"], c=c, alpha=.35, lw=1)
        ax[0].plot(t, df[f"pm_{a}"], c=c, label=f"{a}")
    ax[0].set(title="TCP target in robot base frame\n(faint = desired, solid = reference model)",
              xlabel="time [s]", ylabel="m")
    ax[0].legend(fontsize=8)
    ax[1].plot(P[:, 0], P[:, 1], c="gray", lw=1, label="target path")
    ax[1].scatter(P[0, 0], P[0, 1], c="k", zorder=3, label="home / start")
    ax[1].scatter(P[-1, 0], P[-1, 1], c="r", zorder=3, label="end")
    ax[1].scatter(0, 0, marker="s", c="b", label="robot base")
    th = np.linspace(0, 2 * np.pi, 200)
    ax[1].plot(0.855 * np.cos(th), 0.855 * np.sin(th), ":", c="b", lw=1, label="approx. reach")
    ax[1].set(title="Top view (robot faces +x)", xlabel="x [m]", ylabel="y [m]", aspect="equal")
    ax[1].legend(fontsize=7, loc="lower left")
    ax[2].plot(t, np.degrees(df.psi_h), label="human ψ_h", alpha=.6)
    ax[2].plot(t, np.degrees(df.psi_d), label="robot ψ_d")
    ax2 = ax[2].twinx()
    ax2.plot(t, df.w, "k:", label="w_ψ")
    ax2.set(ylim=(-0.05, 1.05), ylabel="gating w_ψ")
    ax[2].set(title="Swivel: human vs robot target", xlabel="time [s]", ylabel="deg")
    ax[2].legend(fontsize=8, loc="center right")
    fig.suptitle(f"{Path(file).name}  –  {phase}")
    fig.tight_layout()
    out = Path(f"{Path(file).stem}_{phase}_map.png")
    fig.savefig(out, dpi=110)
    csv = Path(f"{Path(file).stem}_{phase}_targets.csv")
    df.to_csv(csv, index=False)
    print(f"saved                : {out.resolve()}\n                       {csv.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--urdf", default="fr3_hand.urdf")
    ap.add_argument("--phase", default="reach")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--absolute", action="store_true")
    ap.add_argument("--role", default="giver")
    ap.add_argument("--side", default="R")
    a = ap.parse_args()
    df, info = run(a.file, a.urdf, a.phase, a.lam, a.kappa, a.absolute, a.role, a.side)
    report_and_plot(df, info, a.file, a.phase)