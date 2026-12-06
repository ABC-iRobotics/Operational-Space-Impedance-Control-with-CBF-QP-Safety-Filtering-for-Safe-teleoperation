"""Step 8: map every recording in a folder, in both modes, and summarise.

usage:  python batch_map.py "data/Bimanual Handovers Dataset/P07_P08/OptiTrack_Global_Frame"
                            [--urdf fr3_hand.urdf] [--phase reach] [--out results_P07_P08]

For each file and each mode (rel = shoulder-relative, abs = absolute) it records:
  reach duration, TCP displacement, max distance from the robot shoulder (reach check),
  peak reference speed, hand rotation, swivel range, gating statistics, torso (shoulder)
  movement.  Also flags files that are byte-identical (possible dataset duplicates).
Writes <out>/summary.csv and <out>/summary.png and prints the main table.
Needs cornell.py and map_arm.py in the same folder.
"""
import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cornell
import map_arm

REACH = 0.855              # approx. FR3 TCP reach from the shoulder (joint 2) [m]
SHOULDER = np.array([0, 0, 0.333])


def metrics(file, urdf, phase, absolute):
    df, info = map_arm.run(file, urdf, phase, absolute=absolute)
    rec = info["rec"]
    sl = cornell.segment(rec, phase) if phase != "all" else slice(None)
    P = df[["pd_x", "pd_y", "pd_z"]].to_numpy()
    psi = np.unwrap(df.psi_h.to_numpy())
    dist = np.linalg.norm(P - SHOULDER, axis=1)
    S = rec.pS[sl]
    W = rec.pW[sl]
    return dict(
        frames=len(df), duration_s=df.t.iloc[-1],
        wrist_move_m=np.linalg.norm(W[-1] - W[0]),
        torso_move_m=np.linalg.norm(S[-1] - S[0]),
        tcp_move_m=np.linalg.norm(P - info["p0"], axis=1).max(),
        max_dist_shoulder_m=dist.max(),
        out_of_reach=bool(dist.max() > REACH),
        peak_speed_mps=np.linalg.norm(df[["vm_x", "vm_y", "vm_z"]].to_numpy(), axis=1).max(),
        hand_rot_deg=df.rot_deg.max(),
        swivel_range_deg=np.degrees(np.ptp(psi)),
        swivel_change_deg=np.degrees(psi[-1] - psi[0]),
        robot_swivel_range_deg=np.degrees(np.ptp(np.unwrap(df.psi_d.to_numpy()))),
        gated_frac=float(np.mean(df.w < 1)),
        frozen_frac=float(np.mean(df.w == 0)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--urdf", default="fr3_hand.urdf")
    ap.add_argument("--phase", default="reach")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    files = sorted(Path(a.folder).glob("P*_P*_*.csv"))
    if not files:
        raise SystemExit(f"no recordings found in {a.folder}")
    out = Path(a.out or f"results_{Path(a.folder).parent.name}")
    out.mkdir(parents=True, exist_ok=True)

    # duplicate check
    hashes = {}
    for f in files:
        hashes.setdefault(hashlib.md5(f.read_bytes()).hexdigest(), []).append(f.name)
    dups = [v for v in hashes.values() if len(v) > 1]

    rows = []
    for n, f in enumerate(files, 1):
        info = cornell.parse_name(f)
        for mode in ("rel", "abs"):
            base = dict(file=f.name, giver=f"P{info['giver']}", kind=info["kind"],
                        object=info["obj"], mode=mode)
            try:
                rows.append({**base, **metrics(f, a.urdf, a.phase, mode == "abs"), "error": ""})
            except Exception as e:                       # keep going, report at the end
                rows.append({**base, "error": f"{type(e).__name__}: {e}"})
        print(f"  [{n}/{len(files)}] {f.name}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)

    ok = df[df.error == ""]
    rel, ab = ok[ok["mode"] == "rel"], ok[ok["mode"] == "abs"]
    pd.set_option("display.width", 200)
    cols = ["file", "duration_s", "wrist_move_m", "torso_move_m", "tcp_move_m",
            "max_dist_shoulder_m", "peak_speed_mps", "swivel_range_deg", "gated_frac"]
    print("\nShoulder-relative mode, per recording:")
    print(rel[cols].round(3).to_string(index=False))

    print("\n=== summary over", len(files), "recordings ===")
    for name, d in (("shoulder-relative", rel), ("absolute", ab)):
        print(f"{name:18s}: TCP move {d.tcp_move_m.median():.3f} m median, "
              f"max dist {d.max_dist_shoulder_m.max():.3f} m, "
              f"out of reach in {d.out_of_reach.sum()}/{len(d)}, "
              f"peak speed {d.peak_speed_mps.max():.2f} m/s")
    print(f"torso movement     : median {rel.torso_move_m.median():.3f} m, "
          f"max {rel.torso_move_m.max():.3f} m")
    print(f"swivel range       : median {rel.swivel_range_deg.median():.1f}°, "
          f"max {rel.swivel_range_deg.max():.1f}°")
    print(f"gating             : reduced in {(rel.gated_frac > 0).sum()}/{len(rel)} recordings, "
          f"frozen in {(rel.frozen_frac > 0).sum()}/{len(rel)}")
    if (rel.out_of_reach).any():
        print("out of reach (rel) :", ", ".join(rel[rel.out_of_reach].file))
    print("duplicates         :", dups if dups else "none")
    errs = df[df.error != ""]
    if len(errs):
        print("ERRORS:")
        print(errs[["file", "mode", "error"]].to_string(index=False))

    # figure
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    x = np.arange(len(rel))
    lab = [f.replace(".csv", "").split("_", 2)[2] + f"\n({g})" for f, g in zip(rel.file, rel.giver)]
    ax[0].bar(x - 0.2, rel.max_dist_shoulder_m, 0.4, label="shoulder-relative")
    ax[0].bar(x + 0.2, ab.max_dist_shoulder_m, 0.4, label="absolute")
    ax[0].axhline(REACH, c="r", ls="--", label=f"FR3 reach ≈ {REACH} m")
    ax[0].set(title="Max TCP distance from robot shoulder", ylabel="m")
    ax[0].set_xticks(x, lab, rotation=90, fontsize=6)
    ax[0].legend(fontsize=8)
    ax[1].scatter(rel.wrist_move_m, rel.tcp_move_m, label="shoulder-relative")
    ax[1].scatter(ab.wrist_move_m, ab.tcp_move_m, label="absolute")
    m = max(rel.wrist_move_m.max(), ab.tcp_move_m.max()) * 1.05
    ax[1].plot([0, m], [0, m], "k:", lw=1)
    ax[1].set(title="Robot TCP move vs human wrist move", xlabel="human wrist [m]",
              ylabel="robot TCP [m]")
    ax[1].legend(fontsize=8)
    ax[2].bar(x, rel.swivel_range_deg, color="#1f77b4", label="swivel range [deg]")
    ax2 = ax[2].twinx()
    ax2.plot(x, rel.gated_frac * 100, "ko", ms=4, label="gated frames [%]")
    ax2.set(ylim=(0, 100), ylabel="gated frames [%]")
    ax[2].set(title="Swivel range and gating (shoulder-relative)", ylabel="deg")
    ax[2].set_xticks(x, lab, rotation=90, fontsize=6)
    fig.suptitle(f"{Path(a.folder).parent.name} – {a.phase} – {len(files)} recordings")
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=110)
    print(f"\nsaved: {(out / 'summary.csv').resolve()}\n       {(out / 'summary.png').resolve()}")


if __name__ == "__main__":
    main()
