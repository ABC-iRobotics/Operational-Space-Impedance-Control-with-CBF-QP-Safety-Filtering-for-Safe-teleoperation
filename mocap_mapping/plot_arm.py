"""Step 6: look at the human arm movement before mapping it to the robot.

usage:  python plot_arm.py <file.csv> [--role giver] [--side R] [--phase reach]
Saves <file>_arm.png next to this script and prints the swivel numbers.
Needs cornell.py in the same folder.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cornell

Z = np.array([0.0, 0.0, 1.0])


def swivel(pS, pE, pW):
    """Method eq. (2): elbow angle around the shoulder-wrist line, measured from vertical.
    Returns psi [rad], |u_perp| [m] (elbow distance from that line), rho [m]
    (horizontal distance of wrist from shoulder)."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--role", default="giver")
    ap.add_argument("--side", default="R")
    ap.add_argument("--phase", default="reach", help="reach / transfer / retreat / all")
    a = ap.parse_args()

    rec = cornell.load(a.file, a.role, a.side)
    sl = slice(None) if a.phase == "all" else cornell.segment(rec, a.phase)
    t = rec.t[sl] - rec.t[sl][0]
    S, E, W = rec.pS[sl], rec.pE[sl], rec.pW[sl]
    res = np.array([swivel(s, e, w) for s, e, w in zip(S, E, W)])
    psi, u, rho = res[:, 0], res[:, 1], res[:, 2]
    w = smoothstep((u - 0.03) / 0.03) * smoothstep((rho - 0.05) / 0.05)   # eq. (7)

    fig = plt.figure(figsize=(13, 5))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    O = S[0]                                     # draw relative to the first shoulder position
    for k in np.linspace(0, len(t) - 1, 6).astype(int):
        P = np.stack([S[k], E[k], W[k]]) - O
        c = plt.cm.viridis(k / max(len(t) - 1, 1))
        ax.plot(P[:, 0], P[:, 1], P[:, 2], "-o", color=c, ms=4, lw=2)
    ax.plot(*(W - O).T, color="gray", lw=1)
    ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="z (up) [m]",
           title=f"{a.side} arm, {a.phase} (dark=start, yellow=end)")
    ax.set_box_aspect((1, 1, 1))
    lim = np.abs(np.concatenate([S, E, W]) - O).max()
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim))

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t, np.degrees(psi), color="#1f77b4")
    ax2.set(title="Swivel angle ψ_h", xlabel="time [s]", ylabel="deg")
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(t, u * 100, label="|u⊥| elbow off line [cm]")
    ax3.plot(t, rho * 100, label="ρ wrist off vertical [cm]")
    ax3.plot(t, w * 10, "k", label="gating w_ψ ×10")
    ax3.axhline(3, ls=":", c="gray")
    ax3.axhline(5, ls=":", c="gray")
    ax3.set(title="Singularity distances and gating", xlabel="time [s]")
    ax3.legend(fontsize=8)
    fig.suptitle(Path(a.file).name)
    fig.tight_layout()
    out = Path(Path(a.file).stem + f"_{a.phase}_arm.png")
    fig.savefig(out, dpi=110)

    print(f"frames            : {len(t)} ({t[-1]:.2f} s)")
    print(f"swivel ψ_h        : start {np.degrees(psi[0]):.1f}°, end {np.degrees(psi[-1]):.1f}°, "
          f"range {np.degrees(np.ptp(np.unwrap(psi))):.1f}°")
    print(f"elbow off line    : min {u.min() * 100:.1f} cm  (gated below 3 cm)")
    print(f"wrist off vertical: min {rho.min() * 100:.1f} cm  (gated below 5 cm)")
    print(f"gating active     : {np.mean(w < 1):.0%} of frames reduced, {np.mean(w == 0):.0%} frozen")
    print(f"saved plot        : {out.resolve()}")


if __name__ == "__main__":
    main()