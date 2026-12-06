"""Is a fast hand rotation a mocap flip (one-frame jump) or a real twist (sustained)?

usage: python rot_spikes.py [file.csv ...]     (default: the 8 reaches with rotation lag > 20 deg)
Reads results_all/data_quality.csv for the pair folder. Needs cornell.py in the same folder.
Per file: raw hand rotation over the reach phase, the 3 biggest single-frame steps (deg and deg/s),
and how many consecutive frames the speed stays above 200 deg/s.
Rule of thumb: one frame with a huge step and calm frames around it = flip -> reject in map_arm.py.
Many consecutive frames above 200 deg/s = real fast twist -> needs a rate limit or a slower reach.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin

import cornell

DEFAULT = ["P30_P29_double_dishes.csv", "P18_P17_single_router.csv", "P22_P21_single_laptop.csv",
           "P23_P24_double_lbox.csv", "P25_P26_double_plushtoy.csv", "P09_P10_double_bag.csv",
           "P11_P12_double_router.csv", "P17_P18_double_clothes.csv"]
ROOT = Path("data/Bimanual Handovers Dataset")

dq = pd.read_csv("results_all/data_quality.csv").set_index("file")
for name in (sys.argv[1:] or DEFAULT):
    f = ROOT / dq.loc[name, "pair"] / "OptiTrack_Global_Frame" / name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = cornell.load(f, "giver", "R")
    idx = list(range(*cornell.segment(rec, "reach").indices(len(rec.t))))
    ks = [k for k in idx if not np.isnan(rec.Rh[k]).any()]
    ang = np.array([np.degrees(np.linalg.norm(pin.log3(rec.Rh[b] @ rec.Rh[a].T))) for a, b in zip(ks[:-1], ks[1:])])
    dt = np.array([rec.t[b] - rec.t[a] for a, b in zip(ks[:-1], ks[1:])])
    rate = ang / dt
    fast = rate > 200
    run = best = 0
    for x in fast:
        run = run + 1 if x else 0
        best = max(best, run)
    top = np.argsort(-ang)[:3]
    t0 = rec.t[idx[0]]
    print(f"\n{name}: frames {len(ks)}, total step sum {ang.sum():.0f} deg")
    print("  biggest steps (t, deg/frame, deg/s): " + "; ".join(
        f"{rec.t[ks[i + 1]] - t0:.2f}s {ang[i]:.0f} {rate[i]:.0f}" for i in top))
    print(f"  frames above 200 deg/s: {int(fast.sum())}, longest consecutive run: {best}")
