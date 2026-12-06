"""Where are the dropouts in one recording, and did the targets jump or re-clutch there?

usage: python gap_report.py <file.csv>        (run map_arm.py on the same file first: it writes
                                               <file>_reach_targets.csv in the current folder)
Prints: raw data gaps in the reach phase (start, length, what is missing), the biggest per-frame jumps
of the human swivel and of the robot target, and the frames where map_arm.py re-clutched.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import cornell

f = Path(sys.argv[1])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rec = cornell.load(f, "giver", "R")
idx = list(range(*cornell.segment(rec, "reach").indices(len(rec.t))))
t0 = rec.t[idx[0]]

names = {"shoulder": rec.pS, "elbow": rec.pE, "wrist": rec.pW, "hand_rot": rec.Rh}
bad = np.array([[np.isnan(a[k]).any() for a in names.values()] for k in idx])
any_bad = bad.any(axis=1)
print(f"{f.name}: reach frames {len(idx)}, {rec.t[idx[-1]] - t0:.2f} s, frames with missing arm data {int(any_bad.sum())}")
k = 0
while k < len(idx):
    if any_bad[k]:
        j = k
        while j + 1 < len(idx) and any_bad[j + 1]:
            j += 1
        what = [n for n, c in zip(names, bad[k:j + 1].any(axis=0)) if c]
        where = "at the START" if k == 0 else ("at the END" if j == len(idx) - 1 else "in the middle")
        print(f"  gap {rec.t[idx[k]] - t0:5.2f} s  length {(j - k + 1) / 120:5.3f} s  {where}  missing: {', '.join(what)}")
        k = j + 1
    else:
        k += 1

tf = Path(f"{f.stem}_reach_targets.csv")
if not tf.exists():
    sys.exit(f"{tf} not found: run map_arm.py on this file first")
d = pd.read_csv(tf)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
dpsi = np.degrees(np.abs(wrap(np.diff(d.psi_h.to_numpy()))))
dp = np.linalg.norm(np.diff(d[["pd_x", "pd_y", "pd_z"]].to_numpy(), axis=0), axis=1)
print("\nbiggest one-frame jumps in the mapped output (time in s):")
print("  human swivel psi_h : " + "; ".join(f"{d.t[i + 1]:.2f}s {dpsi[i]:.0f} deg" for i in np.argsort(-dpsi)[:3]))
print("  robot target p_d   : " + "; ".join(f"{d.t[i + 1]:.2f}s {dp[i] * 100:.1f} cm" for i in np.argsort(-dp)[:3]))
if "reclutch" in d:
    ev = d.t[d.reclutch == 1].round(2).tolist()
    print(f"\nre-clutch events: {len(ev)} {ev}")
