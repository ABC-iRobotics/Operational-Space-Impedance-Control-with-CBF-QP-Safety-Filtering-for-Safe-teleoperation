"""Step 15: choose the motion scale lambda and the robot home position from the Cornell data.

usage:  python home_scale_study.py ["data/Bimanual Handovers Dataset"] [--urdf fr3_hand.urdf]
                                   [--results results_all] [--reach 0.855] [--force]

The mapping is  p_d = p0 + lambda * Ry (x - x0).  The human part D(t) = Ry (x - x0) is computed
once per recording (shoulder-relative, filtered, same as map_arm.py) and cached. Then for a grid
of lambda and home TCP positions p0 = (x0, 0, z0) it counts the reaches that stay inside a simple
FR3 workspace model for the WHOLE reach:
     r_min <= |p - shoulder| <= reach      (shoulder = joint 2 at (0, 0, 0.333))
     z >= z_min                            (stay above the table / base)
The workspace model is approximate; step 16 checks the chosen poses with real inverse kinematics.
Uses only recordings marked OK by data_quality.py.
Outputs in <results>: home_scale_grid.csv, home_scale.png, and a printed table.
Needs cornell.py and map_arm.py in the same folder.
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import map_arm

SHOULDER = np.array([0.0, 0.0, 0.333])
CURRENT_HOME = (0.484, 0.413)                    # TCP of map_arm.Q_HOME
LAMBDAS = np.round(np.arange(0.5, 1.201, 0.05), 2)
X0 = np.round(np.arange(0.25, 0.601, 0.025), 3)
Z0 = np.round(np.arange(0.15, 0.651, 0.025), 3)


def displacements(root, urdf, res, force):
    cache = res / "displacements.npz"
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        print(f"using cached displacements {cache} (use --force to recompute)")
        return list(z["files"]), list(z["givers"]), list(z["D"])
    q = pd.read_csv(res / "data_quality.csv")
    ok = q[q.status == "OK"]
    files, givers, D = [], [], []
    for i, r in enumerate(ok.itertuples(), 1):
        f = Path(root) / r.pair / "OptiTrack_Global_Frame" / r.file
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df, info = map_arm.run(f, urdf, "reach", lam=1.0, absolute=False)
        D.append(df[["pd_x", "pd_y", "pd_z"]].to_numpy() - info["p0"])
        files.append(r.file)
        givers.append(r.giver)
        if i % 50 == 0 or i == len(ok):
            print(f"  displacement {i}/{len(ok)}")
    np.savez(cache, files=np.array(files), givers=np.array(givers),
             D=np.array(D, dtype=object), allow_pickle=True)
    return files, givers, D


def evaluate(D, reach, r_min, z_min):
    """margin[l, i, j, k] = smallest distance [m] to the workspace boundary during recording k,
    for lambda l and home (X0[i], Z0[j]); negative = leaves the workspace."""
    gx, gz = np.meshgrid(X0, Z0, indexing="ij")
    P0 = np.stack([gx, np.zeros_like(gx), gz], -1)          # (nx, nz, 3)
    margin = np.zeros((len(LAMBDAS), len(X0), len(Z0), len(D)), np.float32)
    move = np.array([np.linalg.norm(d, axis=1).max() for d in D])
    for k, d in enumerate(D):
        for l, lam in enumerate(LAMBDAS):
            P = P0[:, :, None, :] + lam * d[None, None]       # (nx, nz, T, 3)
            r = np.linalg.norm(P - SHOULDER, axis=-1)
            m = np.minimum(np.minimum(reach - r, r - r_min), P[..., 2] - z_min)
            margin[l, :, :, k] = m.min(-1)
    return margin, move


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="data/Bimanual Handovers Dataset")
    ap.add_argument("--urdf", default="fr3_hand.urdf")
    ap.add_argument("--results", default="results_all")
    ap.add_argument("--reach", type=float, default=0.855, help="outer radius from joint 2 [m]")
    ap.add_argument("--rmin", type=float, default=0.30, help="inner radius (too close to robot) [m]")
    ap.add_argument("--zmin", type=float, default=0.10, help="lowest TCP height [m]")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    res = Path(a.results)
    files, givers, D = displacements(a.root, a.urdf, res, a.force)
    givers = np.array(givers)
    people = sorted(set(givers))
    print(f"{len(D)} OK recordings, {len(people)} people")

    margin, move = evaluate(D, a.reach, a.rmin, a.zmin)
    inside = margin >= 0
    pct = 100 * inside.mean(-1)                                    # (L, nx, nz)
    robust = np.percentile(margin, 5, axis=-1)                     # 5% worst-case margin [m]
    # worst person: share of that person's reaches inside, minimum over people
    per = np.stack([inside[..., givers == p].mean(-1) for p in people], -1)
    worst = 100 * per.min(-1)

    # reference: current home at lambda = 1
    i0 = int(np.argmin(np.abs(X0 - CURRENT_HOME[0])))
    j0 = int(np.argmin(np.abs(Z0 - CURRENT_HOME[1])))
    l1 = int(np.where(LAMBDAS == 1.0)[0][0])
    print(f"\ncurrent home (x={X0[i0]}, z={Z0[j0]}) at lambda 1.0: {pct[l1, i0, j0]:.1f}% of reaches "
          f"inside, worst person {worst[l1, i0, j0]:.0f}%")

    rows = []
    for l, lam in enumerate(LAMBDAS):
        # best home: highest % inside; among homes within 0.5% of that, the largest margin
        cand = pct[l] >= pct[l].max() - 0.5
        score = np.where(cand, robust[l], -np.inf)
        i, j = np.unravel_index(np.argmax(score), score.shape)
        rows.append(dict(lam=lam, best_x0=X0[i], best_z0=Z0[j], inside_pct=pct[l, i, j],
                         worst_person_pct=worst[l, i, j], margin_p5_cm=100 * robust[l, i, j],
                         inside_pct_current_home=pct[l, i0, j0],
                         robot_move_median_m=lam * np.median(move)))
    best = pd.DataFrame(rows)
    edge = best[(best.best_x0.isin([X0[0], X0[-1]])) | (best.best_z0.isin([Z0[0], Z0[-1]]))]
    if len(edge):
        print(f"NOTE: for lambda {', '.join(map(str, edge.lam))} the best home lies on the edge of "
              f"the searched grid (x {X0[0]}-{X0[-1]}, z {Z0[0]}-{Z0[-1]} m); the optimum may be outside it.")
    print("\nBest home TCP position for each lambda (y = 0, orientation as now);"
          "\nmargin_p5_cm = distance to the workspace boundary that 95% of reaches keep:")
    print(best.round(3).to_string(index=False))

    # full grid to csv
    L, I, J = np.meshgrid(LAMBDAS, X0, Z0, indexing="ij")
    pd.DataFrame(dict(lam=L.ravel(), x0=I.ravel(), z0=J.ravel(), inside_pct=pct.ravel(),
                      worst_person_pct=worst.ravel(), margin_p5_cm=100 * robust.ravel())).to_csv(res / "home_scale_grid.csv", index=False)

    # how much lambda can we keep?  largest lambda with >= 95% and >= 99% inside
    for target in (95, 99, 100):
        okl = best[best.inside_pct >= target]
        if len(okl):
            r = okl.iloc[-1]
            print(f"largest lambda with >= {target}% inside: {r.lam:.2f}  at home "
                  f"x={r.best_x0}, z={r.best_z0}  (worst person {r.worst_person_pct:.0f}%)")
        else:
            print(f"no lambda reaches {target}% inside with this workspace model")

    # figures
    show = [1.0, 0.8, 0.6]
    fig, ax = plt.subplots(1, len(show) + 1, figsize=(5 * (len(show) + 1), 4.4))
    for a_, lam in zip(ax, show):
        l = int(np.where(LAMBDAS == lam)[0][0])
        im = a_.imshow(pct[l].T, origin="lower", aspect="auto", vmin=0, vmax=100, cmap="viridis",
                       extent=[X0[0], X0[-1], Z0[0], Z0[-1]])
        a_.plot(*CURRENT_HOME, "r*", ms=12, label="current home")
        r = best[best.lam == lam].iloc[0]
        a_.plot(r.best_x0, r.best_z0, "wo", mec="k", ms=8, label=f"best: {r.inside_pct:.0f}%")
        a_.set(title=f"λ = {lam}: reaches inside [%]", xlabel="home TCP x [m]", ylabel="home TCP z [m]")
        a_.legend(fontsize=7, loc="upper right")
    fig.colorbar(im, ax=ax[len(show) - 1], fraction=0.046)
    ax[-1].plot(best.lam, best.inside_pct, "o-", label="best home, all reaches")
    ax[-1].plot(best.lam, best.worst_person_pct, "s--", label="best home, worst person")
    ax[-1].plot(best.lam, best.inside_pct_current_home, "^:", label="current home")
    ax[-1].axhline(95, c="gray", lw=0.8)
    ax[-1].set(title="Reaches inside the workspace vs λ", xlabel="λ", ylabel="%", ylim=(0, 102))
    ax[-1].legend(fontsize=8)
    fig.suptitle(f"Home position and scale – {len(D)} reaches, {len(people)} people "
                 f"(reach {a.reach} m, r_min {a.rmin} m, z_min {a.zmin} m)")
    fig.tight_layout()
    fig.savefig(res / "home_scale.png", dpi=110)
    print(f"\nsaved: {(res / 'home_scale.png').resolve()}\n       {(res / 'home_scale_grid.csv').resolve()}")


if __name__ == "__main__":
    main()
