"""Step 16: check with real inverse kinematics (Pinocchio, FR3 URDF) whether the robot can follow
the mapped reaches from a given home position, including the swivel angle.

usage:  python ik_check.py ["data/Bimanual Handovers Dataset"] [--urdf fr3_hand.urdf]
                           [--results results_all] [--force] [--limit N]

Candidates (home TCP position, scale lambda, arm posture); the hand orientation is the same as now:
    current : the present home joint configuration Q_HOME, lambda 1.0
    A       : TCP (0.375, 0, 0.20) m, lambda 1.0, posture with the largest swivel room
    A_low   : same TCP, posture needing the least joint motion per degree of swivel
    B       : TCP (0.400, 0, 0.225) m, lambda 0.9, largest swivel room
The home joint configuration is found by IK; the elbow is put in the middle of the swivel
range the robot has in that posture ("swivel room"). Default: current, A, A_low.

Each reach is then tracked frame by frame (120 Hz) with damped least-squares IK:
    main task: TCP position + orientation from the reference model (pm, Rm)
    null space: swivel angle psi_d (weighted by the gating weight), then joint-limit avoidance
    psi_d is smoothed with the same critically damped filter as pm, Rm (--raw-swivel: unfiltered)
    joints are clamped to the FR3 datasheet limits; a clamp counts as a limit hit.
A reach "succeeds" if: position error < 5 mm, orientation error < 2 deg, no limit hit,
and joint speeds stay below the FR3 limits. For failures the reasons and the joints are listed.
Priorities in the IK: TCP pose > joint-limit avoidance > swivel. The swivel gives way within
8% of a joint limit (like the CBF filter will), and is damped where the robot barely controls it.
    --no-swivel        track the TCP pose only: is the hand path itself feasible?
    --candidates A     only some home candidates (comma list from current, A, A_low, B)
Outputs in <results>: ik_check[_noswivel].csv / .png and a printed summary.
Needs cornell.py and map_arm.py in the same folder. Uses only recordings marked OK.
"""
import argparse
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pinocchio as pin

import map_arm
from map_arm import gate, swivel, wrap

# FR3 datasheet joint limits (tighter than the URDF) and speed limits
Q_LOW = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
Q_HIGH = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
DQ_MAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
RANGE = Q_HIGH - Q_LOW
MID = (Q_HIGH + Q_LOW) / 2
DT = 1 / 120
# (name, home TCP (x, z) or None for Q_HOME, lambda, posture rule)
#   rule "room": the IK solution with the largest swivel room (upright arm, near shoulder singularity)
#   rule "cost": the solution needing the least joint motion per degree of swivel (sideways arm)
CANDIDATES = [("current", None, 1.0, None),
              ("A", (0.375, 0.20), 1.0, "room"),
              ("A_low", (0.375, 0.20), 1.0, "cost"),
              ("B", (0.40, 0.225), 0.9, "room")]
POS_TOL, ORI_TOL = 0.005, np.radians(2)


def quat_xyzw_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class IK:
    def __init__(self, urdf):
        self.r = map_arm.FR3(urdf)
        self.m, self.d = self.r.model, self.r.data
        self.tcp, self.j = self.r.tcp, self.r.j

    def pose(self, q):
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        T = self.d.oMf[self.tcp]
        return T.translation.copy(), T.rotation.copy()

    def psi(self, q):
        pin.forwardKinematics(self.m, self.d, q)
        S, E, W = (self.d.oMi[j].translation for j in self.j)
        return swivel(S, E, W)

    def jpsi(self, q, psi0, h=1e-6):
        g = np.zeros(7)
        for i in range(7):
            qq = q.copy()
            qq[i] += h
            g[i] = wrap(self.psi(qq)[0] - psi0) / h
        return g

    def step(self, q, pd, Rd, psi_t=None, w=0.0, k_psi=1.0, k_lim=0.02, damp=1e-4, max_step=0.15,
             limit_aware=True, mu=1e-2, max_psi_step=np.radians(3), q0=None, speed_budget=None):
        """One damped least-squares step. Returns new q and the indices of joints that hit a limit.
        Priorities: TCP pose  >  joint-limit avoidance  >  swivel.
        limit_aware: the swivel step is scaled down for joints it pushes towards a limit
        (within 8% of their range), and stops at 3% -- what the CBF filter will enforce later.
        mu: damping of the swivel step where the null space barely changes the swivel."""
        pin.computeJointJacobians(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        T = self.d.oMf[self.tcp]
        J = pin.getFrameJacobian(self.m, self.d, self.tcp, pin.LOCAL_WORLD_ALIGNED)
        e = np.r_[pd - T.translation, pin.log3(Rd @ T.rotation.T)]
        Jp = J.T @ np.linalg.inv(J @ J.T + damp * np.eye(6))
        dq = Jp @ e
        N = np.eye(7) - Jp @ J
        lo_m, hi_m = (q - Q_LOW) / RANGE, (Q_HIGH - q) / RANGE       # margins, fraction of range
        g = -k_lim * (q - MID) / (RANGE / 2) ** 2                    # mild centring
        if limit_aware:                                              # barrier inside 10% margin
            g += 0.5 * np.clip((0.10 - lo_m) / 0.10, 0, None) - 0.5 * np.clip((0.10 - hi_m) / 0.10, 0, None)
        dq += N @ g
        if psi_t is not None:
            psi, u, rho = self.psi(q)
            w_eff = min(w, gate(u, rho))                             # robot side gating too
            if w_eff > 0:
                jp = self.jpsi(q, psi)
                a = jp @ N                                           # swivel direction in null space
                want = np.clip(k_psi * w_eff * wrap(psi_t - psi), -max_psi_step, max_psi_step) - jp @ dq
                dqs = a * want / (a @ a + mu)
                if limit_aware:
                    towards = np.where(dqs < 0, lo_m, np.where(dqs > 0, hi_m, 1.0))
                    f = np.clip((towards - 0.03) / 0.05, 0, 1)
                    dqs *= float(np.min(f * f * (3 - 2 * f)))
                if speed_budget is not None:
                    # speed-aware swivel: the swivel may only use the joint-speed room the TCP task leaves
                    # (|q_new - q_frame_start| <= speed_budget per joint); the TCP pose keeps priority
                    base = q + dq - q0
                    sgn, mag = np.sign(dqs), np.abs(dqs)
                    room = np.where(mag > 1e-12, (speed_budget - sgn * base) / np.maximum(mag, 1e-12), np.inf)
                    dqs = dqs * float(np.clip(room.min(), 0.0, 1.0))
                dq += dqs
        n = np.linalg.norm(dq)
        if n > max_step:
            dq *= max_step / n
        qn = q + dq
        hit = np.flatnonzero((qn < Q_LOW - 1e-9) | (qn > Q_HIGH + 1e-9))
        return np.clip(qn, Q_LOW, Q_HIGH), hit

    def swivel_cost(self, q):
        """Joint motion (rad) needed for 1 rad of swivel at a fixed TCP pose."""
        pin.computeJointJacobians(self.m, self.d, q)
        J = pin.getFrameJacobian(self.m, self.d, self.tcp, pin.LOCAL_WORLD_ALIGNED)
        N = np.eye(7) - np.linalg.pinv(J) @ J
        a = self.jpsi(q, self.psi(q)[0]) @ N
        return float(np.linalg.norm(N @ a / (a @ a)))

    def pose_err(self, q, pd, Rd):
        p, R = self.pose(q)
        return np.linalg.norm(pd - p), np.linalg.norm(pin.log3(Rd @ R.T))

    def solve_home(self, p, R, n_seeds=40, rng=None):
        """All distinct IK solutions for the home pose (from many seeds)."""
        rng = rng or np.random.default_rng(0)
        seeds = [map_arm.Q_HOME.copy()] + [rng.uniform(Q_LOW, Q_HIGH) for _ in range(n_seeds)]
        sols = []
        for s in seeds:
            q = s
            for _ in range(300):
                q, _ = self.step(q, p, R, k_lim=0.05)
            ep, er = self.pose_err(q, p, R)
            if ep < 1e-4 and er < 1e-3 and not any(np.abs(q - o).max() < 0.05 for o in sols):
                sols.append(q)
        return sols

    def swivel_room(self, q, p, R, step=np.radians(2), max_deg=180):
        """How far the elbow can swivel in each direction at a fixed TCP pose (deg)."""
        room = {}
        for sgn in (+1, -1):
            qq, total, path = q.copy(), 0.0, [q.copy()]
            for _ in range(int(max_deg / np.degrees(step))):
                psi0 = self.psi(qq)[0]
                for _ in range(6):
                    qq, _ = self.step(qq, p, R, psi_t=wrap(psi0 + sgn * step), w=1.0, k_lim=0.0)
                moved = wrap(self.psi(qq)[0] - psi0)
                ep, er = self.pose_err(qq, p, R)
                if sgn * moved < 0.3 * step or ep > 1e-3 or er > 1e-2:
                    break
                total += moved
                path.append(qq.copy())
            room[sgn] = (np.degrees(total), path)
        return room

    def centered_home(self, p, R, rule="room"):
        """Pick an IK solution by rule ("room" = largest swivel room, "cost" = least joint motion
        per degree of swivel), then put the elbow in the middle of that solution's swivel room."""
        cands = []
        for q in self.solve_home(p, R):
            room = self.swivel_room(q, p, R)
            cands.append((q, room[+1][0], room[-1][0], room, self.swivel_cost(q)))
        if not cands:
            return None, (np.nan, np.nan)
        if rule == "cost":
            useful = [c for c in cands if c[1] - c[2] >= 20] or cands   # ignore tiny rooms
            q, up, down, room, _ = min(useful, key=lambda c: c[4])
        else:
            q, up, down, room, _ = max(cands, key=lambda c: (round(c[1] - c[2]), -c[4]))
        target = (up + down) / 2
        path = room[+1][1] if target > 0 else room[-1][1]
        qc = path[min(int(round(abs(target) / 2)), len(path) - 1)]
        half = (up - down) / 2
        return qc, (-half, half)


def build_inputs(root, urdf, res, force):
    cache = res / "ik_inputs.npz"
    if cache.exists() and not force:
        print(f"using cached IK inputs {cache} (use --force to recompute)")
        z = np.load(cache, allow_pickle=True)
        return [dict(zip(z["keys"], v)) for v in z["rows"]]
    q = pd.read_csv(res / "data_quality.csv")
    ok = q[q.status == "OK"]
    rows = []
    for i, r in enumerate(ok.itertuples(), 1):
        f = Path(root) / r.pair / "OptiTrack_Global_Frame" / r.file
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df, info = map_arm.run(f, urdf, "reach", lam=1.0, absolute=False)
        Rm = np.stack([quat_xyzw_to_R(v) for v in df[["Rm_qx", "Rm_qy", "Rm_qz", "Rm_qw"]].to_numpy()])
        rows.append(dict(file=r.file, giver=r.giver,
                         Dm=df[["pm_x", "pm_y", "pm_z"]].to_numpy() - info["p0"],
                         Rm=Rm, dpsi=np.unwrap(wrap(df.psi_d.to_numpy() - info["psi0"])),
                         w=df.w.to_numpy()))
        if i % 50 == 0 or i == len(ok):
            print(f"  prepared {i}/{len(ok)}")
    keys = list(rows[0].keys())
    np.savez(cache, keys=np.array(keys), rows=np.array([[r[k] for k in keys] for r in rows], dtype=object))
    return rows


def smooth_swivel(dpsi, w=8.0):
    """Critically damped 2nd-order filter on the swivel target (same as the reference model for
    position and orientation). The mapping itself passes psi_d unfiltered; this smooths it."""
    x, v, out = dpsi[0], 0.0, []
    for target in dpsi:
        a = w * w * (target - x) - 2 * w * v
        v += a * DT
        x += v * DT
        out.append(x)
    return np.array(out)


def slew(x, max_rate):
    """Rate-limit a 1-D signal (units per second). max_rate 0 = off."""
    if not max_rate:
        return x
    out, m = np.array(x, float), max_rate * DT
    for t in range(1, len(out)):
        out[t] = out[t - 1] + np.clip(out[t] - out[t - 1], -m, m)
    return out


def slew_rot(Rs, max_dps):
    """Limit the angular speed of a rotation sequence (deg/s). 0 = off."""
    if not max_dps:
        return Rs
    out, m = [Rs[0]], np.radians(max_dps) * DT
    for R in Rs[1:]:
        w = pin.log3(R @ out[-1].T)
        n = np.linalg.norm(w)
        out.append(pin.exp3(w * min(1.0, m / n) if n > 0 else w) @ out[-1])
    return np.stack(out)


def track(ik, q_home, p_home, lam, rec, smooth=True, swivel=True, swivel_rate=0.0, rot_rate=0.0,
          filtered_speed=False, speed_aware=0.0):
    q = q_home.copy()
    psi_home = ik.psi(q_home)[0]
    dpsi = smooth_swivel(rec["dpsi"]) if smooth else rec["dpsi"]
    dpsi_free = dpsi                                       # smoothed human swivel, before any rate limit
    dpsi = slew(dpsi, np.radians(swivel_rate))             # swivel target rate limit [deg/s -> rad/s]
    Rref = slew_rot(rec["Rm"], rot_rate)                   # reference rotation rate limit [deg/s]
    rot_lag = max(np.linalg.norm(pin.log3(Rref[t] @ rec["Rm"][t].T)) for t in range(len(Rref)))
    qs = [q_home.copy()]
    ep_max = er_max = vel = psi_err = psi_lag = 0.0
    marg, hits, first_hit = np.inf, set(), None
    psi_prev, achieved, acc = psi_home, [0.0], 0.0
    for t in range(len(rec["Dm"])):
        pd_ = p_home + lam * rec["Dm"][t]
        Rd = Rref[t]                    # reference orientation (already contains the home orientation)
        psi_t = psi_home + dpsi[t] if swivel else None
        q_prev = q.copy()
        for _ in range(3):
            q, h = ik.step(q, pd_, Rd, psi_t=psi_t, w=rec["w"][t], q0=q_prev,
                           speed_budget=speed_aware * DQ_MAX * DT if speed_aware else None)
            if len(h):
                hits.update(int(j) + 1 for j in h)
                if first_hit is None:
                    first_hit = (int(h[0]) + 1, t)
        qs.append(q.copy())
        ep, er = ik.pose_err(q, pd_, Rd)
        ep_max, er_max = max(ep_max, ep), max(er_max, er)
        if t:
            vel = max(vel, np.max(np.abs(q - q_prev) / DT / DQ_MAX))
        marg = min(marg, np.min(np.minimum(q - Q_LOW, Q_HIGH - q) / RANGE))
        psi, u, rho = ik.psi(q)
        if gate(u, rho) >= 0.5:          # count swivel changes only away from the robot's own
            acc += wrap(psi - psi_prev)  # singularities (no 180 deg flips in the total)
        psi_prev = psi
        achieved.append(acc)
        if swivel and rec["w"][t] >= 1.0:
            psi_err = max(psi_err, abs(wrap(psi - psi_t)))
            psi_lag = max(psi_lag, abs(wrap(psi - (psi_home + dpsi_free[t]))))   # lag behind the human, any limiter
    Q = np.array(qs)
    W = 6                                                   # 50 ms window: speed of the motion, not solver jitter
    vel_f = float(np.max(np.abs(Q[W:] - Q[:-W]) / (W * DT) / DQ_MAX)) if len(Q) > W else 0.0
    vel_used = vel_f if filtered_speed else vel
    reasons = []
    if ep_max >= POS_TOL:
        reasons.append("position")
    if er_max >= ORI_TOL:
        reasons.append("orientation")
    if hits:
        reasons.append("limit")
    if vel_used >= 1:
        reasons.append("speed")
    return dict(pos_err_mm=1000 * ep_max, ori_err_deg=np.degrees(er_max), limit_hit=bool(hits),
                hit_joints=" ".join(f"j{j}" for j in sorted(hits)),
                first_hit=f"j{first_hit[0]} @ {first_hit[1] * DT:.2f}s" if first_hit else "",
                min_limit_margin=marg, peak_speed_ratio=vel, peak_speed_ratio_f=vel_f,
                rot_lag_deg=np.degrees(rot_lag),
                swivel_requested_deg=np.degrees(np.ptp(dpsi)),
                swivel_achieved_deg=np.degrees(np.ptp(achieved)),
                swivel_err_deg=np.degrees(psi_err), swivel_lag_deg=np.degrees(psi_lag), reasons=" + ".join(reasons))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="data/Bimanual Handovers Dataset")
    ap.add_argument("--urdf", default="fr3_hand.urdf")
    ap.add_argument("--results", default="results_all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N recordings (quick test)")
    ap.add_argument("--candidates", default="current,A,A_low",
                    help="comma list from: current, A, A_low, B")
    ap.add_argument("--no-swivel", action="store_true", help="track the TCP pose only (no swivel task)")
    ap.add_argument("--swivel-rate", type=float, default=0.0, help="limit the swivel target speed [deg/s], 0 = off")
    ap.add_argument("--rot-rate", type=float, default=0.0, help="limit the reference rotation speed [deg/s], 0 = off")
    ap.add_argument("--speed-aware", type=float, default=0.0, metavar="F",
                    help="swivel only uses joint-speed room left by the TCP task: |dq| <= F*DQ_MAX per frame "
                         "(e.g. 0.9), 0 = off. swivel_err_deg then shows the real lag behind the smoothed target")
    ap.add_argument("--filtered-speed", action="store_true",
                    help="success uses joint speed over 50 ms (peak_speed_ratio_f) instead of frame-to-frame")
    ap.add_argument("--raw-swivel", action="store_true", help="do not smooth psi_d (as map_arm.py does now)")
    a = ap.parse_args()
    res = Path(a.results)
    tag = "_noswivel" if a.no_swivel else ""
    if a.swivel_rate:
        tag += f"_sw{a.swivel_rate:g}"
    if a.rot_rate:
        tag += f"_rot{a.rot_rate:g}"
    if a.speed_aware:
        tag += f"_sa{a.speed_aware:g}"
    if a.filtered_speed:
        tag += "_fs"
    recs = build_inputs(a.root, a.urdf, res, a.force)
    if a.limit:
        recs = recs[:a.limit]
    ik = IK(a.urdf)
    p_cur, R0 = ik.pose(map_arm.Q_HOME)
    wanted = [c.strip() for c in a.candidates.split(",")]

    homes = {}
    print("\nHome configurations:")
    for name, pos, lam, rule in CANDIDATES:
        if name not in wanted:
            continue
        if pos is None:
            q = map_arm.Q_HOME.copy()
            room = ik.swivel_room(q, p_cur, R0)
            rng_ = (room[-1][0], room[+1][0])
            p = p_cur
        else:
            p = np.array([pos[0], 0.0, pos[1]])
            q, rng_ = ik.centered_home(p, R0, rule)
            if q is None:
                print(f"  {name}: NO IK SOLUTION for TCP {p} with the current hand orientation")
                continue
        homes[name] = (q, p, lam, rng_)
        m = np.min(np.minimum(q - Q_LOW, Q_HIGH - q) / RANGE)
        print(f"  {name:8s} TCP {np.round(p, 3)}  lambda {lam}  q = {np.round(np.degrees(q)).astype(int)} deg\n"
              f"           swivel room at home: {rng_[0]:+.0f}° … {rng_[1]:+.0f}°,  "
              f"joint motion per 1° of swivel: {ik.swivel_cost(q):.1f}°,  "
              f"closest joint-limit margin {100 * m:.0f}% of range")

    rows = []
    t0 = time.time()
    for name, (q, p, lam, rng_) in homes.items():
        for i, rec in enumerate(recs, 1):
            r = track(ik, q, p, lam, rec, smooth=not a.raw_swivel, swivel=not a.no_swivel,
                      swivel_rate=a.swivel_rate, rot_rate=a.rot_rate, filtered_speed=a.filtered_speed,
                      speed_aware=a.speed_aware)
            r.update(candidate=name, file=rec["file"], giver=rec["giver"])
            rows.append(r)
            if i % 50 == 0 or i == len(recs):
                print(f"  {name}: tracked {i}/{len(recs)}  ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rows)
    df["success"] = df.reasons == ""
    df["swivel_ok"] = df.swivel_err_deg < 5
    df.to_csv(res / f"ik_check{tag}.csv", index=False)

    mode = "TCP pose only (no swivel task)" if a.no_swivel else "TCP pose + swivel (limit-aware)"
    print(f"\nResults over {len(recs)} reaches – {mode}:")
    agg = dict(success_pct=("success", lambda x: 100 * x.mean()),
               limit_hit_pct=("limit_hit", lambda x: 100 * x.mean()),
               pos_err_p95_mm=("pos_err_mm", lambda x: x.quantile(.95)),
               ori_err_p95_deg=("ori_err_deg", lambda x: x.quantile(.95)),
               speed_ratio_p95=("peak_speed_ratio", lambda x: x.quantile(.95)),
               speed_f_p95=("peak_speed_ratio_f", lambda x: x.quantile(.95)),
               rot_lag_max_deg=("rot_lag_deg", "max"),
               limit_margin_min_pct=("min_limit_margin", lambda x: 100 * x.min()))
    if not a.no_swivel:
        agg.update(swivel_followed_pct=("swivel_ok", lambda x: 100 * x.mean()),
                   swivel_err_p95_deg=("swivel_err_deg", lambda x: x.quantile(.95)),
                   swivel_lag_p95_deg=("swivel_lag_deg", lambda x: x.quantile(.95)))
    s = df.groupby("candidate", sort=False).agg(**agg)
    pd.set_option("display.width", 220)
    print(s.round(2).to_string())
    print("\n(success = pos err < 5 mm, ori err < 2°, no joint-limit hit, joint speeds below FR3 limits"
          + ("" if a.no_swivel else ";\n swivel_followed = swivel error < 5° whenever the gating weight is 1") + ")")

    for name in homes:
        d = df[df.candidate == name]
        bad = d[~d.success]
        print(f"\n=== {name}: {len(bad)} of {len(d)} reaches fail ===")
        if not len(bad):
            continue
        print("why (a reach can fail for several reasons):")
        for r in ("position", "orientation", "limit", "speed"):
            n = bad.reasons.str.contains(r).sum()
            print(f"   {r:12s} {n:4d}")
        j = bad.hit_joints.str.split().explode().dropna()
        if len(j):
            print("joints that hit a limit (number of reaches): "
                  + ", ".join(f"{k} {v}" for k, v in j.value_counts().sort_index().items()))
        pp = d.groupby("giver").success.agg(lambda x: 100 * (1 - x.mean())).sort_values(ascending=False)
        print("failure rate by person (worst 8): "
              + ", ".join(f"{g} {v:.0f}%" for g, v in pp.head(8).items()))
        print("worst 5 by position error:")
        print(bad.nlargest(5, "pos_err_mm")[["file", "pos_err_mm", "ori_err_deg", "first_hit",
                                             "peak_speed_ratio", "swivel_err_deg", "reasons"]]
              .round(2).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    names = list(homes)
    ax[0].boxplot([100 * df[df.candidate == n].min_limit_margin for n in names])
    ax[0].set_xticks(range(1, len(names) + 1), names)
    ax[0].set(title="Closest approach to a joint limit per reach", ylabel="% of joint range")
    if not a.no_swivel:
        for n in names:
            d = df[df.candidate == n]
            ax[1].scatter(d.swivel_requested_deg, d.swivel_achieved_deg, s=10, alpha=.6, label=n)
        mx = df.swivel_requested_deg.max() * 1.05
        ax[1].plot([0, mx], [0, mx], "k:", lw=1)
        ax[1].set(title="Swivel range: requested vs achieved", xlabel="requested ψ_d range [deg]",
                  ylabel="robot achieved [deg]")
        ax[1].legend(fontsize=8)
    else:
        for n in names:
            ax[1].hist(df[df.candidate == n].peak_speed_ratio, bins=40, histtype="step", label=n)
        ax[1].axvline(1, c="r", ls="--", lw=1)
        ax[1].set(title="Peak joint speed / FR3 limit per reach", xlabel="ratio", ylabel="reaches",
                  yscale="log")
        ax[1].legend(fontsize=8)
    for n in names:
        ax[2].hist(df[df.candidate == n].pos_err_mm, bins=40, histtype="step", label=n)
    ax[2].axvline(1000 * POS_TOL, c="r", ls="--", lw=1)
    ax[2].set(title="Max TCP position error per reach", xlabel="mm", ylabel="reaches", yscale="log")
    ax[2].legend(fontsize=8)
    fig.suptitle(f"IK check on the FR3 – {len(recs)} reaches – {mode}"
                 + ("" if a.no_swivel else ("  (raw ψ_d)" if a.raw_swivel else "  (ψ_d smoothed)")))
    fig.tight_layout()
    fig.savefig(res / f"ik_check{tag}.png", dpi=110)
    print(f"\nsaved: {(res / f'ik_check{tag}.csv').resolve()}\n       {(res / f'ik_check{tag}.png').resolve()}")


if __name__ == "__main__":
    main()